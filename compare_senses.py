"""Find SAE latents that separate the battery and attack senses of "charge".

1. Pick candidates on 15 sentences per sense.
2. Confirm them on 5 held-out sentences per sense.

Choose a layer with: python compare_senses.py --layer 4
"""

import torch

from sense_sentences import CHARGE_ATTACK_SENTENCES, CHARGE_BATTERY_SENTENCES
from setup_model import encode, layer_from_command_line, load, neuronpedia_url


HELD_OUT = {
    "The drone takes two hours to charge",
    "We stopped at the station so the truck could charge",
    "My car battery ran out of charge",
    "The flashlight still holds a charge",
    "The tablet lasts ten hours on a single charge",
    "The general ordered his soldiers to charge",
    "The wild boar stamped its feet, ready to charge",
    "The infantry was crushed by the enemy charge",
    "The archers stopped the first charge",
    "The goat knocked him over with a sudden charge",
}

TOP_K = 10


def split(sentences):
    find = [s for s in sentences if s not in HELD_OUT]
    held = [s for s in sentences if s in HELD_OUT]
    assert len(held) == 5, "HELD_OUT no longer matches sense_sentences.py"
    return find, held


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


def encode_senses(model, sae):
    """Return {sense: (finding latents, held-out latents)}."""
    data = {}
    for name, sentences in (
        ("battery", CHARGE_BATTERY_SENTENCES),
        ("attack", CHARGE_ATTACK_SENTENCES),
    ):
        find, held = split(sentences)
        data[name] = encode(model, sae, find), encode(model, sae, held)
    return data


def find_latents(own_data, other_data):
    """Return (candidate ids, best first; whether each was confirmed)."""
    ids = candidates(own_data[0], other_data[0])
    return ids, survives(ids, own_data[1], other_data[1])


def main():
    layer = layer_from_command_line()
    model, sae = load(layer)
    data = encode_senses(model, sae)

    for name, other_name in (("battery", "attack"), ("attack", "battery")):
        own, own_held = data[name]
        other, other_held = data[other_name]
        ids, passed = find_latents(data[name], data[other_name])
        print(f"\n{name.upper()} candidates ({int(passed.sum())} of {len(ids)} confirmed)")
        print("latent | finding: mean own/other, fires own/other | held-out: same")
        for i, ok in zip(ids.tolist(), passed.tolist()):
            cells = []
            for a, b in ((own, other), (own_held, other_held)):
                n = len(a)
                cells.append(
                    f"{a[:, i].mean():5.2f}/{b[:, i].mean():5.2f}  "
                    f"{int((a[:, i] > 0).sum()):>2}/{n} vs {int((b[:, i] > 0).sum())}/{n}"
                )
            print(f"{i:>6} | {cells[0]} | {cells[1]} | {'PASS' if ok else 'fail'}")

    print("\nWORD LATENTS (fire on all 30 finding sentences)")
    both = torch.cat([data["battery"][0], data["attack"][0]])
    ids = (rate(both) == 1).nonzero().flatten()
    for i in ids[both.mean(0)[ids].argsort(descending=True)][:5].tolist():
        b, a = (data[n][0][:, i].mean() for n in ("battery", "attack"))
        print(f"{i:>6} | mean battery {b:5.2f}, attack {a:5.2f}")

    print(f"\nLook up a latent: {neuronpedia_url(layer, '<latent>')}")


if __name__ == "__main__":
    main()
