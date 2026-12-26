"""Run the pun test at every GPT-2 layer, then save a CSV and a two-part chart.

    python all_layers.py --word charge  run everything for one word
    python all_layers.py --plot-only    redraw the chart from the saved CSV

Each word has its own CSV and chart in results/, replaced on every run.

Top chart: how many puns and non-puns fire the best latent of both senses.
Bottom chart: how often each best latent fires on non-puns that clearly have its
meaning. Where this is low, the top chart says little about that layer.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import PercentFormatter

from compare_senses import confirmed_latents, encode_senses
from pun_test import best_only, strengths
from setup_model import encode, load, load_sae
from words import add_word_option, get_word

LAYERS = range(12)
RESULTS = Path(__file__).parent / "results"


def csv_file(word):
    return RESULTS / f"{word.name}_all_layers.csv"


def chart_file(word):
    return RESULTS / f"{word.name}_all_layers.png"


def test_layer(layer, model, sae, word):
    """Return one row of results. Blank values mean the test was not possible."""
    senses = encode_senses(model, sae, word)
    confirmed = confirmed_latents(senses)
    puns = encode(model, sae, word.puns)
    non_puns = encode(model, sae, word.non_puns)
    row = {"layer": layer}

    for name, ids in confirmed.items():
        own = torch.tensor([s == name for s in word.non_pun_senses])
        row[f"{name}_confirmed"] = len(ids)
        row[f"{name}_best"] = ids[0] if ids else ""
        row[f"{name}_detected"] = int((non_puns[own][:, ids[0]] > 0).sum()) if ids else ""
        row[f"{name}_non_puns"] = int(own.sum())

    testable = all(confirmed.values())
    both, backup = {}, {}
    for name, acts in (("puns", puns), ("non_puns", non_puns)):
        if testable:
            both[name] = (strengths(acts, senses, best_only(confirmed)) > 0).all(0)
            backup[name] = strengths(acts, senses, confirmed).amin(0)
        row[f"both_fire_{name}"] = int(both[name].sum()) if testable else ""
        row[f"backup_{name}"] = round(backup[name].mean().item(), 4) if testable else ""
    row["only_pun_pairs"] = int((both["puns"] & ~both["non_puns"]).sum()) if testable else ""
    row["only_non_pun_pairs"] = int((both["non_puns"] & ~both["puns"]).sum()) if testable else ""
    return row


def run(word):
    model, sae = load(LAYERS[0])
    rows = []
    for layer in LAYERS:
        if layer != LAYERS[0]:
            sae = load_sae(layer)
        rows.append(test_layer(layer, model, sae, word))
        print(rows[-1], flush=True)
    RESULTS.mkdir(exist_ok=True)
    with open(csv_file(word), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot(word):
    with open(csv_file(word), newline="") as f:
        rows = list(csv.DictReader(f))
    layers = [int(r["layer"]) for r in rows]

    def column(key, total=None):
        """Values as numbers, with gaps where there was no test."""
        return [
            float("nan") if r[key] == "" else int(r[key]) / (int(r[total]) if total else 1)
            for r in rows
        ]

    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": ink})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7.6), sharex=True)

    def line(ax, values, label, color, marker, hollow=False):
        # Hollow markers are larger, so both stay visible when values coincide.
        ax.plot(
            layers, values, label=label, color=color, linewidth=2, marker=marker,
            markersize=12 if hollow else 7, markerfacecolor="none" if hollow else color,
            markeredgecolor=color, markeredgewidth=2 if hollow else 0, clip_on=False, zorder=3,
        )

    n = len(word.puns)
    line(top, column("both_fire_non_puns"), "Non-puns", "#f47230", "s", hollow=True)
    line(top, column("both_fire_puns"), "Puns", "#257de0", "o")
    top.set_ylim(0, n)
    top.set_yticks(range(0, n + 1, max(1, n // 5)))
    top.set_ylabel(f"Sentences (of {n})", color=muted)
    top.set_title(
        f'"{word.name}": sentences where both top latents fire',
        loc="left", fontweight="bold", pad=36,
    )

    first, second = word.senses
    for sense, color, marker, hollow in (
        (second, "#f2a600", "s", True),
        (first, "#00b894", "o", False),
    ):
        total = rows[0][f"{sense}_non_puns"]
        line(
            bottom, column(f"{sense}_detected", f"{sense}_non_puns"),
            f"{sense.capitalize()} latent on {total} {sense} non-puns", color, marker, hollow,
        )
    bottom.set_ylim(0, 1)
    bottom.yaxis.set_major_formatter(PercentFormatter(1))
    bottom.set_ylabel("Share where it fires", color=muted)
    bottom.set_title(
        "Can we trust this layer? Top latents on their own meaning",
        loc="left", fontweight="bold", pad=36,
    )
    bottom.set_xlabel("GPT-2 layer", color=muted)
    bottom.set_xticks(layers)

    for ax in (top, bottom):
        ax.set_xlim(layers[0] - 0.5, layers[-1] + 0.5)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.tick_params(colors=muted, length=0)
        ax.legend(
            loc="lower left", bbox_to_anchor=(-0.01, 1.04), ncols=2, frameon=False,
            labelcolor=muted, borderaxespad=0.2,
        )
        for r in rows:
            if r["both_fire_puns"] == "":
                x = int(r["layer"])
                ax.axvspan(x - 0.5, x + 0.5, color="#f3f3f3", linewidth=0, zorder=0)
                if ax is top:
                    ax.text(
                        x, n / 2, "no test possible", rotation=90, ha="center", va="center",
                        color=muted, fontsize=9,
                    )

    fig.tight_layout(h_pad=2)
    fig.savefig(chart_file(word), dpi=160, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true", help="redraw from the saved CSV")
    add_word_option(parser)
    args = parser.parse_args()
    word = get_word(args.word)
    if not args.plot_only:
        run(word)
    plot(word)
    print(f"\nSaved {csv_file(word).name} and {chart_file(word).name} in {RESULTS}")
