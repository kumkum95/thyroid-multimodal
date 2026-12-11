"""The availability curves: ranking survives the empty record, probability does not.

    python scripts/make_availability_figure.py

Two stacked panels sharing an x-axis, which is the fraction of held-out
patients whose TI-RADS category was recorded. The left edge is the complete
record every published fusion number is reported on; the right edge is a clinic
with no reader to write a grade.

(a) area under the ROC curve. The arms separate, but the two late-fusion arms
    sit on top of each other: told or not told what it received, a stacked
    model ranks almost identically.

(b) expected calibration error, on the same draws. Here the two late-fusion
    arms come apart, and that is the finding: what an unannounced missing field
    costs is paid in the probability, not in the ranking.

Spread across draws is shaded. Identity is carried by marker and line style as
well as colour, so the figure survives greyscale printing. Scores are read from
the experiment's own output file at draw time: this script will not invent a
number and refuses to draw if the run has not happened.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#1a1a1a"
MUTED = "#6b6b6b"

# Drawing and legend order: the single-modality references first in neutral
# tones, the concatenation arms in cool ones, and the two late-fusion arms
# last, in the one warm pair, because the comparison between them is the point.
STYLE = {
    "clinical only":    dict(color="#2A6FA8", ls="-", marker="o"),
    "image only":       dict(color="#6b6b6b", ls=(0, (1, 2)), marker=""),
    "early, imputed":   dict(color="#7B5EA7", ls=(0, (5, 2)), marker="^"),
    "early, aware":     dict(color="#2E7D63", ls=(0, (3, 1, 1, 1)), marker="v"),
    "late, imputed":    dict(color="#B07A2B", ls=(0, (4, 1, 1, 1)), marker="D"),
    "late, aware":      dict(color="#C0452F", ls="-", marker="s"),
}

# "early, indicator" is measured and reported in the table but left out of the
# figure: it tracks "early, imputed" closely on AUC and would add a seventh
# line for no gain in what the picture has to say.


def load(results: str) -> dict:
    p = Path(results)
    if not p.exists():
        raise SystemExit(
            f"{p} not found -- run scripts/run_missing_clinical.py first; "
            "this figure plots measured scores and will not invent them.")
    blob = json.loads(p.read_text())
    missing = [k for k in STYLE if k not in blob.get("curve", {})]
    if missing:
        raise SystemExit(f"no curve recorded for {missing} in {p}")
    first = blob["curve"]["late, aware"]
    lacks = [k for k in ("mean", "ece") if k not in next(iter(first.values()))]
    if lacks:
        raise SystemExit(
            f"{p} records no {lacks} -- re-run scripts/run_missing_clinical.py, "
            "which now measures calibration alongside the ranking.")
    return blob


def panel(ax, curve, levels, key, *, shade) -> None:
    for name, st in STYLE.items():
        rows = [curve[name][f"{x:.2f}"] for x in levels]
        y = np.array([r[key] for r in rows])
        if shade:
            lo = np.array([r["min"] for r in rows])
            hi = np.array([r["max"] for r in rows])
            ax.fill_between(levels, lo, hi, color=st["color"], alpha=0.11, lw=0)
        ax.plot(levels, y, lw=1.15, color=st["color"], ls=st["ls"],
                marker=st["marker"], ms=3.0, mew=0.8, mfc="white",
                label=name, zorder=3)
    ax.set_xlim(1.03, -0.03)       # left to right reads as the record emptying
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{x:.0%}" for x in levels])
    ax.grid(True, lw=0.3, color="#e8e8e8", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def build(results: str, out: Path) -> None:
    blob = load(results)
    curve = blob["curve"]
    levels = sorted({float(k) for k in curve["late, aware"]}, reverse=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "savefig.bbox": "standard",      # fixed canvas: nothing is clipped
        "axes.linewidth": 0.6,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
    })

    fig, axes = plt.subplots(2, 1, figsize=(3.46, 4.02), sharex=True)
    fig.subplots_adjust(left=0.145, right=0.975, top=0.945, bottom=0.095,
                        hspace=0.2)

    panel(axes[0], curve, levels, "mean", shade=True)
    axes[0].set_ylabel("area under the ROC curve", fontsize=6.6)
    axes[0].set_title("(a)  the ranking holds", fontsize=7.0, color=INK,
                      loc="left", pad=4)
    leg = axes[0].legend(fontsize=5.4, loc="lower left", frameon=True,
                         handlelength=2.6, borderpad=0.4, labelspacing=0.28)
    leg.get_frame().set_linewidth(0.4)
    leg.get_frame().set_edgecolor("#cccccc")

    panel(axes[1], curve, levels, "ece", shade=False)
    axes[1].set_ylabel("expected calibration error", fontsize=6.6)
    axes[1].set_xlabel("fraction of patients whose TI-RADS category "
                       "was recorded", fontsize=6.6)
    axes[1].set_title("(b)  the probability does not", fontsize=7.0, color=INK,
                      loc="left", pad=4)

    # The one gap the paper is about, drawn where it is widest.
    gap_lo = curve["late, aware"]["0.00"]["ece"]
    gap_hi = curve["late, imputed"]["0.00"]["ece"]
    axes[1].annotate("", xy=(0.0, gap_lo), xytext=(0.0, gap_hi),
                     arrowprops=dict(arrowstyle="<->", lw=0.7, color=MUTED))
    axes[1].text(0.052, (gap_lo + gap_hi) / 2,
                 f"{gap_hi - gap_lo:.3f}", fontsize=5.6, color=MUTED,
                 ha="left", va="center",
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.0))

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix("." + ext), dpi=400)
    plt.close(fig)
    print(f"  wrote {out.with_suffix('.pdf')} and {out.with_suffix('.png')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/probe/missing_clinical.json")
    ap.add_argument("--out", default="paper/figs/fig_availability")
    args = ap.parse_args()
    build(args.results, Path(args.out))


if __name__ == "__main__":
    main()
