"""Do the battery and attack latents for "charge" both fire on puns?

Main measure: how many sentences fire both BATTERY and ATTACK, puns vs non-puns.
Backup measure: the same idea using all confirmed latents for each sense, summed.

Strengths are relative to the average on that sense's own sentences, so 1.0
means "as strong as in a normal battery (or attack) sentence".
"""

import torch

from puns import CHARGE_NON_PUNS, CHARGE_PUNS
from sense_sentences import CHARGE_ATTACK_SENTENCES, CHARGE_BATTERY_SENTENCES
from setup_model import last_token_latents, load

BATTERY = 21650
ATTACK = 23271

# Latents confirmed on held-out sentences by compare_senses.py.
BATTERY_GROUP = [21650, 16757, 4131, 14645, 21974, 12459, 6367, 16980]
ATTACK_GROUP = [23271, 18358, 2163, 3260, 11131, 11919]


def main():
    assert len(CHARGE_PUNS) == len(CHARGE_NON_PUNS), "each pun needs a matching non-pun"
    model, sae = load()

    def encode(sentences):
        return torch.stack([last_token_latents(model, sae, s) for s in sentences])

    battery_acts = encode(CHARGE_BATTERY_SENTENCES)
    attack_acts = encode(CHARGE_ATTACK_SENTENCES)
    sets = {"puns": encode(CHARGE_PUNS), "non-puns": encode(CHARGE_NON_PUNS)}
    sentences = {"puns": CHARGE_PUNS, "non-puns": CHARGE_NON_PUNS}

    def strengths(acts, battery_ids, attack_ids):
        """Battery and attack strength per sentence, relative to normal."""
        b = acts[:, battery_ids].sum(1) / battery_acts[:, battery_ids].sum(1).mean()
        a = acts[:, attack_ids].sum(1) / attack_acts[:, attack_ids].sum(1).mean()
        return b, a

    both_fire, weaker = {}, {}
    for name, acts in sets.items():
        b, a = strengths(acts, [BATTERY], [ATTACK])
        group_b, group_a = strengths(acts, BATTERY_GROUP, ATTACK_GROUP)
        both_fire[name] = (b > 0) & (a > 0)
        weaker[name] = torch.minimum(group_b, group_a)
        print(f"\n{name.upper()}\n      main pair      all confirmed")
        print("    battery attack  battery attack")
        for i, text in enumerate(sentences[name]):
            mark = "BOTH" if both_fire[name][i] else ""
            print(
                f"{i + 1:>2}   {b[i]:5.2f}  {a[i]:5.2f}    {group_b[i]:5.2f}  {group_a[i]:5.2f}"
                f"  {mark:4}  {text}"
            )
        print(
            f"avg  {b.mean():5.2f}  {a.mean():5.2f}    {group_b.mean():5.2f}  {group_a.mean():5.2f}"
            f"   | battery fires {int((b > 0).sum())}/{len(b)}, attack fires {int((a > 0).sum())}/{len(a)}"
        )

    n = len(CHARGE_PUNS)
    pun, non = both_fire["puns"], both_fire["non-puns"]
    print(f"\nMAIN: both fire on {int(pun.sum())}/{n} puns and {int(non.sum())}/{n} non-puns")
    print(f"  pairs with only the pun: {int((pun & ~non).sum())}, only the non-pun: {int((non & ~pun).sum())}")

    pun, non = weaker["puns"], weaker["non-puns"]
    print("BACKUP: strength of the weaker sense, all confirmed latents")
    print(f"  puns {pun.mean():.2f}, non-puns {non.mean():.2f}, pun higher in {int((pun > non).sum())}/{n} pairs")
    for name, acts in (("battery", battery_acts), ("attack", attack_acts)):
        score = torch.minimum(*strengths(acts, BATTERY_GROUP, ATTACK_GROUP)).mean()
        print(f"  for reference, plain {name} sentences: {score:.2f}")


if __name__ == "__main__":
    main()
