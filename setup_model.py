"""Load GPT-2 small and a pretrained residual-stream SAE.

Import `load` and `last_token_latents` from other scripts, or run this file
directly to check that everything works.

Every script takes the layer as an option: python setup_model.py --layer 4
"""

import argparse

import torch
from sae_lens import SAE, HookedSAETransformer

RELEASE = "gpt2-small-res-jb"
DEFAULT_LAYER = 8


def layer_from_command_line():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--layer", type=int, choices=range(12), default=DEFAULT_LAYER, help="GPT-2 layer, 0 to 11"
    )
    return parser.parse_args().layer


def neuronpedia_url(layer, latent):
    return f"https://www.neuronpedia.org/gpt2-small/{layer}-res-jb/{latent}"


def load(layer=DEFAULT_LAYER, device="cpu"):
    """Return (model, sae). The SAE reads the residual stream entering `layer`."""
    # from_pretrained's default weight processing matches how this SAE was trained.
    model = HookedSAETransformer.from_pretrained("gpt2", device=device)
    model.eval()
    return model, load_sae(layer, device)


def load_sae(layer, device="cpu"):
    sae = SAE.from_pretrained(RELEASE, f"blocks.{layer}.hook_resid_pre", device=device)
    sae.eval()
    return sae


@torch.no_grad()
def last_token_latents(model, sae, text):
    """Return the SAE latent activations at the last token of `text`."""
    hook = sae.cfg.metadata.hook_name
    layer = int(hook.split(".")[1])
    # Later layers and earlier tokens aren't needed, so skip them for speed.
    _, cache = model.run_with_cache(text, names_filter=hook, stop_at_layer=layer + 1)
    return sae.encode(cache[hook][:, -1])[0]


def encode(model, sae, sentences):
    """Return a grid of last-token latents: one row per sentence."""
    return torch.stack([last_token_latents(model, sae, s) for s in sentences])


@torch.no_grad()
def check(model, sae):
    """Print how faithfully the SAE reconstructs GPT-2 on a short passage."""
    text = (
        "The city council met on Tuesday to discuss the new library. Several "
        "residents said the old building was too small, while others worried "
        "about the cost. The mayor promised that a decision would be made "
        "before the end of the year."
    )
    hook = sae.cfg.metadata.hook_name
    tokens = model.to_tokens(text)
    loss, cache = model.run_with_cache(tokens, return_type="loss", names_filter=hook)
    # Skip the start-of-text token: its activation is a huge outlier.
    resid = cache[hook][0, 1:]
    latents = sae.encode(resid)
    recon = sae.decode(latents)
    explained = 1 - (resid - recon).pow(2).sum() / (resid - resid.mean(0)).pow(2).sum()

    def splice(act, hook):
        act[:, 1:] = sae.decode(sae.encode(act[:, 1:]))
        return act

    def ablate(act, hook):
        act[:, 1:] = 0
        return act

    sae_loss = model.run_with_hooks(tokens, return_type="loss", fwd_hooks=[(hook, splice)])
    zero_loss = model.run_with_hooks(tokens, return_type="loss", fwd_hooks=[(hook, ablate)])
    print(f"Hook: {hook}, latents: {sae.cfg.d_sae}")
    print(f"Active latents per token: {(latents > 0).float().sum(-1).mean():.1f}")
    print(f"Variance explained: {explained:.1%}")
    print(f"Loss: GPT-2 {loss:.3f}, with SAE {sae_loss:.3f}, layer zeroed {zero_loss:.3f}")


if __name__ == "__main__":
    layer = layer_from_command_line()
    model, sae = load(layer)
    check(model, sae)

    text = "I tried to make a robot buffalo stampede but it ran out of charge"
    print(f"\n{text!r}\nLast token: {model.to_str_tokens(text)[-1]!r}")
    values, ids = last_token_latents(model, sae, text).topk(10)
    for value, idx in zip(values.tolist(), ids.tolist()):
        print(f"  latent {idx:>5}  activation {value:6.2f}  {neuronpedia_url(layer, idx)}")
