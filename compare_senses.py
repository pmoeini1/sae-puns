"""Find SAE latents that separate the battery and attack senses of "charge".

1. Pick candidates on 15 sentences per sense.
2. Confirm them on 5 held-out sentences per sense.
3. Repeat with shuffled sense labels to see how many would survive by luck.
"""

import torch

from sense_sentences import CHARGE_ATTACK_SENTENCES, CHARGE_BATTERY_SENTENCES
from setup_model import LAYER, last_token_latents, load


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
SHUFFLES = 500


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


def main():
    model, sae = load()

    def encode(sentences):
        return torch.stack([last_token_latents(model, sae, s) for s in sentences])

    data = {}
    for name, sentences in (
        ("battery", CHARGE_BATTERY_SENTENCES),
        ("attack", CHARGE_ATTACK_SENTENCES),
    ):
        find, held = split(sentences)
        data[name] = encode(find), encode(held)

    for name, other_name in (("battery", "attack"), ("attack", "battery")):
        own, own_held = data[name]
        other, other_held = data[other_name]
        ids = candidates(own, other)
        passed = survives(ids, own_held, other_held)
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

    # Latents that never fire cannot be candidates, so drop them for speed.
    pool = torch.cat([both, data["battery"][1], data["attack"][1]])
    pool = pool[:, (pool > 0).any(0)]
    generator = torch.Generator().manual_seed(0)
    counts = []
    for _ in range(SHUFFLES):
        a, b, a_held, b_held = pool[torch.randperm(40, generator=generator)].split([15, 15, 5, 5])
        counts.append(
            sum(
                int(survives(candidates(x, y), xh, yh).sum())
                for x, y, xh, yh in ((a, b, a_held, b_held), (b, a, b_held, a_held))
            )
        )
    counts = torch.tensor(counts).float()
    print(
        f"\nCHANCE CHECK: with shuffled labels, {counts.mean():.2f} latents confirmed "
        f"on average (both senses together), at most {int(counts.max())} in {SHUFFLES} shuffles"
    )
    print(f"\nLook up a latent: https://www.neuronpedia.org/gpt2-small/{LAYER}-res-jb/<latent>")


if __name__ == "__main__":
    main()
