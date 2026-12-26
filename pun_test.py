"""Do the battery and attack latents for "charge" both fire on puns?

Each layer has its own SAE, so the sense latents are found afresh for the chosen
layer using compare_senses.py: python pun_test.py --layer 4

Main measure: how many sentences fire the best confirmed latent of both senses,
puns vs non-puns.
Backup measure: the same idea using all confirmed latents for each sense, summed.

Strengths are relative to the average on that sense's own sentences, so 1.0
means "as strong as in a normal battery (or attack) sentence".
"""

import torch

from compare_senses import encode_senses, find_latents
from puns import CHARGE_NON_PUNS, CHARGE_PUNS
from setup_model import encode, layer_from_command_line, load, neuronpedia_url


def confirmed_latents(senses):
    """Return {sense: confirmed latent ids, best first}."""
    confirmed = {}
    for name, other_name in (("battery", "attack"), ("attack", "battery")):
        ids, passed = find_latents(senses[name], senses[other_name])
        confirmed[name] = ids[passed].tolist()
    return confirmed


def strength(acts, sense_acts, ids):
    """Summed activation of `ids` per sentence, relative to that sense's own sentences."""
    return acts[:, ids].sum(1) / sense_acts[:, ids].sum(1).mean()


def main():
    assert len(CHARGE_PUNS) == len(CHARGE_NON_PUNS), "each pun needs a matching non-pun"
    layer = layer_from_command_line()
    model, sae = load(layer)

    senses = encode_senses(model, sae)
    confirmed = confirmed_latents(senses)
    print(f"\nLAYER {layer}")
    for name in confirmed:
        print(f"{name} latents: {confirmed[name]}")
        if confirmed[name]:
            print(f"  best: {neuronpedia_url(layer, confirmed[name][0])}")
    if not all(confirmed.values()):
        print("A sense has no confirmed latents at this layer, so there is no pun test to run.")
        return

    battery_group, attack_group = confirmed["battery"], confirmed["attack"]
    battery_acts = torch.cat(senses["battery"])
    attack_acts = torch.cat(senses["attack"])
    sets = {
        "puns": encode(model, sae, CHARGE_PUNS),
        "non-puns": encode(model, sae, CHARGE_NON_PUNS),
    }
    sentences = {"puns": CHARGE_PUNS, "non-puns": CHARGE_NON_PUNS}

    def strengths(acts, battery_ids, attack_ids):
        """Battery and attack strength per sentence, relative to normal."""
        return strength(acts, battery_acts, battery_ids), strength(acts, attack_acts, attack_ids)

    both_fire, weaker = {}, {}
    for name, acts in sets.items():
        b, a = strengths(acts, battery_group[:1], attack_group[:1])
        group_b, group_a = strengths(acts, battery_group, attack_group)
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
        score = torch.minimum(*strengths(acts, battery_group, attack_group)).mean()
        print(f"  for reference, plain {name} sentences: {score:.2f}")


if __name__ == "__main__":
    main()
