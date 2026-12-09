"""The calibration figure: what the prevalence shift costs, in two panels.

    python scripts/make_calibration_figure.py

(a) reliability on the held-out split. The uncorrected curve sits above the
    diagonal throughout -- the model under-states malignancy on a cohort that
    has more of it -- and the prior-corrected curve returns to it. Temperature
    is not drawn because at T = 1.009 it is visually indistinguishable from the
    uncorrected curve, which is the point being made about it.

(b) the same three development-chosen thresholds before and after the
    correction, on the sensitivity-specificity plane. Each arrow is one
    threshold that did not move while its operating point slid, which is the
    cost the aggregate calibration numbers hide.

Both panels read from the experiment's own output file. Identity is carried by
marker and line style as well as colour, so the figure survives greyscale
printing.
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

RAW = "#2A6FA8"
COR = "#C0452F"
INK = "#1a1a1a"
MUTED = "#6b6b6b"

RAW_KEY = "test, raw"
COR_KEY = "test, temperature + prior shift"


def load(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(
            f"{p} not found -- run scripts/run_multimodal_calibration.py "
            "first; this figure plots measured values and will not invent "
            "them.")
    blob = json.loads(p.read_text())
    for k in (RAW_KEY, COR_KEY):
        if k not in blob["conditions"]:
            raise SystemExit(f"condition {k!r} missing from {p}")
        if "reliability" not in blob["conditions"][k]:
            raise SystemExit(
                f"{p} has no reliability curve for {k!r} -- re-run "
                "scripts/run_multimodal_calibration.py, which now records one "
                "per condition.")
    return blob


def panel_reliability(ax, blob) -> None:
    ax.plot([0, 1], [0, 1], lw=0.7, color="#999999", ls=(0, (4, 3)), zorder=1)
    ax.text(0.62, 0.55, "perfect", fontsize=5.6, color="#999999",
            rotation=38, ha="center", va="center")

    for key, col, mk, fill, ls, lab in (
            (RAW_KEY, RAW, "o", RAW, "-", "as fitted on development"),
            (COR_KEY, COR, "s", "white", (0, (3, 1.6)), "with prior shift")):
        pts = np.asarray(blob["conditions"][key]["reliability"], dtype=float)
        x, y, n = pts[:, 0], pts[:, 1], pts[:, 2]
        ax.plot(x, y, lw=1.1, color=col, ls=ls, zorder=3, label=lab)
        ax.scatter(x, y, s=4 + 22 * np.sqrt(n / n.max()), marker=mk,
                   facecolor=fill, edgecolor=col, linewidth=0.8, zorder=4)

    # The whole mechanism in one annotation: the gap is a location shift.
    ax.annotate("", xy=(0.46, 0.48), xytext=(0.46, 0.63),
                arrowprops=dict(arrowstyle="<->", lw=0.7, color=MUTED))
    ax.text(0.43, 0.555, "under-states\nmalignancy", fontsize=5.4,
            color=MUTED, ha="right", va="center")

    ax.set_xlabel("mean predicted probability", fontsize=6.6)
    ax.set_ylabel("observed malignancy rate", fontsize=6.6)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    leg = ax.legend(fontsize=5.8, loc="lower right", frameon=True,
                    handlelength=2.4, borderpad=0.4)
    leg.get_frame().set_linewidth(0.4)
    leg.get_frame().set_edgecolor("#cccccc")
    ax.set_title("(a)  reliability on the held-out split", fontsize=7.0,
                 color=INK, loc="left", pad=4)


def panel_operating(ax, blob) -> None:
    raw = blob["conditions"][RAW_KEY]["at"]
    cor = blob["conditions"][COR_KEY]["at"]
    names = list(raw)

    for name in names:
        a, b = raw[name], cor[name]
        ax.annotate("", xy=(b["specificity"], b["sensitivity"]),
                    xytext=(a["specificity"], a["sensitivity"]),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=MUTED,
                                    shrinkA=3.0, shrinkB=3.0))

    ax.scatter([raw[n]["specificity"] for n in names],
               [raw[n]["sensitivity"] for n in names],
               s=26, marker="o", facecolor=RAW, edgecolor=RAW, linewidth=0.8,
               zorder=4, label="as fitted on development")
    ax.scatter([cor[n]["specificity"] for n in names],
               [cor[n]["sensitivity"] for n in names],
               s=26, marker="s", facecolor="white", edgecolor=COR,
               linewidth=1.0, zorder=4, label="with prior shift")

    labels = {"0.5": ("thr 0.50", -0.012, -0.024),
              "Youden (dev)": ("Youden, thr 0.234", -0.012, 0.022),
              "sens>=0.90 (dev)": ("sens $\\geq$ 0.90, thr 0.173",
                                   -0.014, 0.0)}
    for name in names:
        txt, dx, dy = labels.get(name, (name, 0.01, 0.01))
        a = raw[name]
        ha = "left" if dx > 0 else "right"
        ax.text(a["specificity"] + dx, a["sensitivity"] + dy, txt,
                fontsize=5.4, color=INK, ha=ha, va="center")

    ax.text(0.995, 0.999, "the thresholds did not move;",
            fontsize=5.6, color=MUTED, ha="right", va="top")
    ax.text(0.995, 0.979, "the operating points did",
            fontsize=5.6, color=MUTED, ha="right", va="top")

    ax.set_xlabel("specificity", fontsize=6.6)
    ax.set_ylabel("sensitivity", fontsize=6.6)
    ax.set_xlim(0.56, 1.0)
    ax.set_ylim(0.755, 1.008)
    leg = ax.legend(fontsize=5.8, loc="lower left", frameon=True,
                    borderpad=0.4)
    leg.get_frame().set_linewidth(0.4)
    leg.get_frame().set_edgecolor("#cccccc")
    ax.set_title("(b)  the three development-chosen thresholds, applied "
                 "unchanged", fontsize=7.0, color=INK, loc="left", pad=4)


def build(results: str, out: Path) -> None:
    blob = load(results)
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

    fig, axes = plt.subplots(2, 1, figsize=(3.46, 3.78))
    fig.subplots_adjust(left=0.145, right=0.975, top=0.945, bottom=0.085,
                        hspace=0.46)
    panel_reliability(axes[0], blob)
    panel_operating(axes[1], blob)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, lw=0.3, color="#e8e8e8", zorder=0)
        ax.set_axisbelow(True)

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix("." + ext), dpi=400)
    plt.close(fig)
    print(f"  wrote {out.with_suffix('.pdf')} and {out.with_suffix('.png')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results",
                    default="outputs/probe/multimodal_calibration.json")
    ap.add_argument("--out", default="paper/figs/fig_calibration")
    args = ap.parse_args()
    build(args.results, Path(args.out))


if __name__ == "__main__":
    main()
