"""Do the latents for both senses of a word fire on puns?

Each layer has its own SAE, so the sense latents are found afresh for the chosen
word and layer: python pun_test.py --word charge --layer 4

Main measure: how many sentences fire the best confirmed latent of both senses,
puns vs non-puns.
Backup measure: the same idea using all confirmed latents for each sense, summed.

Strengths are relative to the average on that sense's own sentences, so 1.0
means "as strong as in a normal sentence with that meaning".
"""

import torch

from compare_senses import confirmed_latents, encode_senses
from setup_model import encode, load, neuronpedia_url
from words import word_and_layer_from_command_line


def strengths(acts, senses, latents):
    """One row per sense: summed activation per sentence, relative to normal."""
    rows = []
    for sense, ids in latents.items():
        normal = torch.cat(senses[sense])[:, ids].sum(1).mean()
        rows.append(acts[:, ids].sum(1) / normal)
    return torch.stack(rows)


def best_only(latents):
    return {sense: ids[:1] for sense, ids in latents.items()}


def main():
    word, layer = word_and_layer_from_command_line()
    model, sae = load(layer)

    senses = encode_senses(model, sae, word)
    confirmed = confirmed_latents(senses)
    print(f"\n{word.name.upper()}, LAYER {layer}")
    for sense, ids in confirmed.items():
        print(f"{sense} latents: {ids}")
        if ids:
            print(f"  best: {neuronpedia_url(layer, ids[0])}")
    if not all(confirmed.values()):
        print("A sense has no confirmed latents at this layer, so there is no pun test to run.")
        return

    first, second = confirmed
    header = f"{first[:7]:>7}{second[:7]:>8}"
    both_fire, weaker = {}, {}
    for name, sentences in (("puns", word.puns), ("non-puns", word.non_puns)):
        acts = encode(model, sae, sentences)
        main_pair = strengths(acts, senses, best_only(confirmed))
        group = strengths(acts, senses, confirmed)
        both_fire[name] = (main_pair > 0).all(0)
        weaker[name] = group.amin(0)
        print(f"\n{name.upper()}\n      main pair          all confirmed")
        print(f"   {header}  {header}")
        for i, text in enumerate(sentences):
            (b, a), (group_b, group_a) = main_pair[:, i], group[:, i]
            mark = "BOTH" if both_fire[name][i] else ""
            print(f"{i + 1:>2}   {b:5.2f}   {a:5.2f}    {group_b:5.2f}   {group_a:5.2f}  {mark:4}  {text}")
        (b, a), (group_b, group_a) = main_pair.mean(1), group.mean(1)
        fires = (main_pair > 0).sum(1).tolist()
        n = len(sentences)
        print(
            f"avg  {b:5.2f}   {a:5.2f}    {group_b:5.2f}   {group_a:5.2f}"
            f"   | {first} fires {fires[0]}/{n}, {second} fires {fires[1]}/{n}"
        )

    n = len(word.puns)
    pun, non = both_fire["puns"], both_fire["non-puns"]
    print(f"\nMAIN: both fire on {int(pun.sum())}/{n} puns and {int(non.sum())}/{n} non-puns")
    print(f"  pairs with only the pun: {int((pun & ~non).sum())}, only the non-pun: {int((non & ~pun).sum())}")

    pun, non = weaker["puns"], weaker["non-puns"]
    print("BACKUP: strength of the weaker sense, all confirmed latents")
    print(f"  puns {pun.mean():.2f}, non-puns {non.mean():.2f}, pun higher in {int((pun > non).sum())}/{n} pairs")
    for sense in confirmed:
        score = strengths(torch.cat(senses[sense]), senses, confirmed).amin(0).mean()
        print(f"  for reference, plain {sense} sentences: {score:.2f}")


if __name__ == "__main__":
    main()
