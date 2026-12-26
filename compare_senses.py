"""Find SAE latents that separate the two senses of a word.

1. Pick candidates on the finding sentences for each sense.
2. Confirm them on 5 held-out sentences per sense.

Choose a word and layer with: python compare_senses.py --word charge --layer 4
"""

import torch

from setup_model import encode, load, neuronpedia_url
from words import word_and_layer_from_command_line

TOP_K = 10


def rate(acts):
    """Fraction of sentences on which each latent fires."""
    return (acts > 0).float().mean(0)


def candidates(own, other):
    """Latents firing on most `own` and few `other` sentences, by mean difference."""
    diff = own.mean(0) - other.mean(0)
    selective = (rate(own) >= 0.5) & (rate(other) <= 0.15)
    ids = selective.nonzero().flatten()
    return ids[diff[ids].argsort(descending=True)][:TOP_K]


def survives(ids, own, other):
    """Held-out test: fires on at least 3 of 5 `own` and at most 1 of 5 `other`."""
    return (rate(own)[ids] >= 0.6) & (rate(other)[ids] <= 0.2)


def encode_senses(model, sae, word):
    """Return {sense: (finding latents, held-out latents)}."""
    data = {}
    for sense, sentences in word.senses.items():
        find = [s for s in sentences if s not in word.held_out]
        held = [s for s in sentences if s in word.held_out]
        data[sense] = encode(model, sae, find), encode(model, sae, held)
    return data


def find_latents(data):
    """Return {sense: (candidate ids, best first; whether each was confirmed)}."""
    first, second = data
    found = {}
    for sense, other in ((first, second), (second, first)):
        ids = candidates(data[sense][0], data[other][0])
        found[sense] = ids, survives(ids, data[sense][1], data[other][1])
    return found


def confirmed_latents(data):
    """Return {sense: confirmed latent ids, best first}."""
    return {sense: ids[passed].tolist() for sense, (ids, passed) in find_latents(data).items()}


def main():
    word, layer = word_and_layer_from_command_line()
    model, sae = load(layer)
    data = encode_senses(model, sae, word)

    for sense, (ids, passed) in find_latents(data).items():
        (other,) = set(data) - {sense}
        print(f"\n{sense.upper()} candidates ({int(passed.sum())} of {len(ids)} confirmed)")
        print("latent | finding: mean own/other, fires own/other | held-out: same")
        for i, ok in zip(ids.tolist(), passed.tolist()):
            cells = []
            for a, b in zip(data[sense], data[other]):
                cells.append(
                    f"{a[:, i].mean():5.2f}/{b[:, i].mean():5.2f}  "
                    f"{int((a[:, i] > 0).sum()):>2}/{len(a)} vs {int((b[:, i] > 0).sum())}/{len(b)}"
                )
            print(f"{i:>6} | {cells[0]} | {cells[1]} | {'PASS' if ok else 'fail'}")

    both = torch.cat([find for find, _ in data.values()])
    print(f"\nWORD LATENTS (fire on all {len(both)} finding sentences)")
    ids = (rate(both) == 1).nonzero().flatten()
    for i in ids[both.mean(0)[ids].argsort(descending=True)][:5].tolist():
        means = ", ".join(f"{sense} {find[:, i].mean():5.2f}" for sense, (find, _) in data.items())
        print(f"{i:>6} | mean {means}")

    print(f"\nLook up a latent: {neuronpedia_url(layer, '<latent>')}")


if __name__ == "__main__":
    main()
