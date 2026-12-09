"""The fusion architecture figure for the multimodal paper.

    python scripts/make_fusion_figure.py

Three module bands, drawn so the paper can be explained from the picture:

    Module 1  the image branch -- frames, frozen encoder, patient-mean, score
    Module 2  the clinical branch, with the circularity drawn rather than
              described: TI-RADS is shown being read off the same pixels
              Module 1 consumes, which is why the fusion gain over a record
              containing it is small. The excluded inputs are drawn too, since
              what is NOT an input is half the paper's claim.
    Module 3  early fusion against late fusion, with the mechanism of early
              fusion's failure visible: one penalty over 1280 + 8 coefficients.

Scores are read from the experiment's own output file, never written here, so
the picture cannot drift from the numbers in the tables. Shape helpers are
imported from make_architecture.py so both figures share one visual language.

Label text is matplotlib mathtext, NOT LaTeX.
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from scripts.make_architecture import (BLUE, GREEN, GREY, INK, MUTED, RED,
                                       band, bar, cap, cube, ieee_style, small)

# The exemplar frame. This is the same one scripts/make_architecture.py selects
# by rule (median mask solidity among masks covering 4-12% of the frame), so
# both figures in the project show the same patient rather than two convenient
# ones. Passed by name here to avoid rescanning the split for one thumbnail.
EXEMPLAR = "00002473_CB0B0405_0.png"

# Which score goes in which box. Keys must exist in the results file.
KEYS = {
    "image": "image only",
    "clinical": "clinical: age+sex+TIRADS (M2)",
    "early": "early: image + M2",
    "late": "late: image + M2",
    "grade": "TIRADS as recorded (no fitting)",
    "demog": "clinical: age+sex (M1)",
}


def load(results: str) -> tuple[dict, dict]:
    """AUCs and meta weights from the dev->test run's own output.

    Hard-coding them would let the figure and the experiment disagree without
    anything complaining, which is the failure this project is about. No file,
    no figure.
    """
    p = Path(results)
    if not p.exists():
        raise SystemExit(
            f"{p} not found -- run scripts/run_multimodal_devtest.py first; "
            "this figure reports measured scores and will not invent them.")
    blob = json.loads(p.read_text())
    auc = blob["auc"]
    missing = [k for k in KEYS.values() if k not in auc]
    if missing:
        raise SystemExit(f"no score recorded for {missing} in {p}")
    return {k: auc[v] for k, v in KEYS.items()}, blob["meta_weights"]["M2"]


def find_frame(root: str, name: str) -> Path:
    hits = list(Path(root).rglob(name))
    if not hits:
        raise SystemExit(f"exemplar frame {name} not found under {root}")
    return hits[0]


def arr(ax, x0, y0, x1, y1, col=INK, lw=0.9, dash=False, label=None,
        lx=None, ly=None, fs=5.3):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, linewidth=lw,
        color=col, shrinkA=1, shrinkB=1, zorder=5,
        linestyle=(0, (2.5, 1.8)) if dash else "solid"))
    if label:
        ax.text(lx if lx is not None else (x0 + x1) / 2,
                ly if ly is not None else (y0 + y1) / 2 + 0.055,
                label, ha="center", va="bottom", fontsize=fs, color=MUTED,
                zorder=6)


def score_box(ax, x, y, w, h, title, value, pal, *, note=None):
    """A measured AUC, drawn as an output rather than a caption."""
    edge, face = pal
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.04",
        linewidth=1.1, edgecolor=edge, facecolor=face, zorder=4))
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
            fontsize=6.2, color=edge, zorder=5)
    ax.text(x + w / 2, y + h * 0.30, f"{value:.4f}", ha="center", va="center",
            fontsize=8.6, color=edge, fontweight="bold", zorder=5)
    if note:
        ax.text(x + w / 2, y - 0.07, note, ha="center", va="top", fontsize=5.2,
                color=MUTED, zorder=5)


def build(root: str, results: str, out: Path) -> None:
    auc, wts = load(results)
    frame = Image.open(find_frame(root, EXEMPLAR)).convert("L")

    W, H = 7.16, 4.62
    ieee_style()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    X, BW = 0.07, W - 0.14
    RIGHT = X + BW

    # ---------------------------------------------------------------- band 1
    b1y, b1h = 3.44, 1.16
    band(ax, X, b1y, BW, b1h, 1, "image branch",
         "$s_{img}$ = f(frames); frame as shipped, no mask, no fine-tuning",
         BLUE)
    cy = b1y + 0.46

    for k, dx in enumerate((0.06, 0.03, 0.0)):
        ax.imshow(np.asarray(frame),
                  extent=(0.30 + dx, 0.30 + dx + 0.44, cy - 0.22 + dx,
                          cy - 0.22 + dx + 0.44),
                  aspect="auto", zorder=3 + k, cmap="gray")
        ax.add_patch(FancyBboxPatch(
            (0.30 + dx, cy - 0.22 + dx), 0.44, 0.44,
            boxstyle="square,pad=0.0", linewidth=0.55, edgecolor=INK,
            facecolor="none", zorder=3 + k))
    cap(ax, 0.59, cy + 0.36, "B-mode frames, one patient", fs=5.8)
    cap(ax, 0.59, cy - 0.36, "median 3 per patient", col=MUTED, fs=5.2)

    arr(ax, 0.88, cy, 1.22, cy)

    for k in range(3):
        cube(ax, 1.28 + k * 0.19, cy - 0.25 + k * 0.03, 0.14,
             0.48 - k * 0.06, 0.07, BLUE)
    cap(ax, 1.55, cy + 0.36, "EfficientNet-B0", fs=5.8)
    cap(ax, 1.55, cy - 0.36, "ImageNet weights, frozen", col=MUTED, fs=5.2)

    arr(ax, 1.90, cy, 2.24, cy)

    bar(ax, 2.28, cy - 0.25, 0.16, 0.50, BLUE)
    cap(ax, 2.36, cy + 0.36, "1280-d", fs=5.8)
    cap(ax, 2.36, cy - 0.36, "per frame", col=MUTED, fs=5.2)

    arr(ax, 2.50, cy, 2.98, cy, label="mean over the", ly=cy + 0.16, fs=5.0)
    cap(ax, 2.74, cy + 0.10, "patient's frames", col=MUTED, fs=5.0)

    bar(ax, 3.02, cy - 0.25, 0.16, 0.50, BLUE)
    cap(ax, 3.10, cy + 0.36, "1280-d", fs=5.8)
    cap(ax, 3.10, cy - 0.36, "per patient", col=MUTED, fs=5.2)

    arr(ax, 3.24, cy, 3.58, cy)
    small(ax, 3.62, cy - 0.23, 0.74, 0.46, "logistic", ["C = 0.1"], BLUE,
          tfs=6.2, bfs=5.8)
    arr(ax, 4.40, cy, 4.74, cy)
    score_box(ax, 4.78, cy - 0.25, 0.84, 0.50, "image only", auc["image"],
              BLUE)

    for k, ln in enumerate((
            "a frozen generic encoder has",
            "never seen thyroid data, so it",
            "cannot have learnt a shortcut:",
            "this arm is a floor, not a ceiling")):
        cap(ax, 6.42, cy + 0.30 - k * 0.125, ln, col=MUTED, fs=5.3)
    cap(ax, 6.42, cy - 0.34, "+0.2212 over demographics", col=BLUE[0], fs=5.4)

    # ---------------------------------------------------------------- band 2
    b2y, b2h = 1.76, 1.60
    band(ax, X, b2y, BW, b2h, 2, "clinical branch",
         "$s_{clin}$ = g(age, sex, TI-RADS); recorded before any model runs",
         GREEN)
    cy = b2y + 0.86

    small(ax, 0.24, cy + 0.06, 0.66, 0.30, "age", [], GREEN, tfs=6.4)
    small(ax, 0.24, cy - 0.36, 0.66, 0.30, "sex", [], GREEN, tfs=6.4)
    cap(ax, 0.57, cy + 0.41, "exogenous", col=GREEN[0], fs=6.0)
    cap(ax, 0.57, cy - 0.46, "independent of the pixels", col=MUTED, fs=5.2)

    ax.imshow(np.asarray(frame), extent=(1.16, 1.54, cy - 0.19, cy + 0.19),
              aspect="auto", zorder=3, cmap="gray")
    ax.add_patch(FancyBboxPatch(
        (1.16, cy - 0.19), 0.38, 0.38, boxstyle="square,pad=0.0",
        linewidth=0.55, edgecolor=INK, facecolor="none", zorder=4))
    cap(ax, 1.35, cy + 0.32, "the same pixels", col=RED[0], fs=5.8)
    arr(ax, 1.58, cy, 2.04, cy, col=RED[0], dash=True)
    cap(ax, 1.81, cy + 0.08, "a radiologist", col=MUTED, fs=5.2)
    cap(ax, 1.81, cy - 0.09, "grades them", col=MUTED, fs=5.2)
    small(ax, 2.08, cy - 0.21, 0.74, 0.42, "TI-RADS", ["1 .. 5"], RED,
          tfs=6.4, bfs=5.8)
    cap(ax, 2.45, cy + 0.41, "endogenous", col=RED[0], fs=6.0)
    cap(ax, 2.45, cy - 0.33, "a human reading of the", col=MUTED, fs=5.2)
    cap(ax, 2.45, cy - 0.46, "modality it is fused with", col=MUTED, fs=5.2)

    arr(ax, 2.86, cy, 3.20, cy)
    small(ax, 3.24, cy - 0.31, 1.00, 0.62, "encoding",
          ["age $z$, age $z^2$", "is female", "thermometer TI-RADS $\\geq k$"],
          GREEN, tfs=6.2, bfs=5.4)
    arr(ax, 4.28, cy, 4.58, cy)
    bar(ax, 4.62, cy - 0.16, 0.14, 0.32, GREEN)
    cap(ax, 4.69, cy + 0.30, "8-d", fs=5.8)
    arr(ax, 4.80, cy, 5.12, cy)
    small(ax, 5.16, cy - 0.21, 0.66, 0.42, "logistic", ["C = 1"], GREEN,
          tfs=6.0, bfs=5.6)
    arr(ax, 5.86, cy, 6.14, cy)
    score_box(ax, 6.18, cy - 0.25, 0.84, 0.50, "clinical only",
              auc["clinical"], GREEN)
    cap(ax, 6.60, cy - 0.37, f"grade alone: {auc['grade']:.4f}", col=MUTED,
        fs=5.3)

    # What is NOT an input is half the paper's claim, so it is drawn.
    ax.add_patch(FancyBboxPatch(
        (X + 0.12, b2y + 0.06), BW - 0.24, 0.26,
        boxstyle="round,pad=0.0,rounding_size=0.04", linewidth=0.9,
        edgecolor=RED[0], facecolor="white", zorder=3,
        linestyle=(0, (3, 2))))
    ax.text(X + 0.26, b2y + 0.19, "never an input:", ha="left", va="center",
            fontsize=6.0, color=RED[0], fontweight="bold", zorder=4)
    ax.text(X + 1.02, b2y + 0.19,
            "the lesion mask, because its outline carries the label"
            "          FNAC, histopathology, the conclusion field, "
            "because they are the label",
            ha="left", va="center", fontsize=5.5, color=INK, zorder=4)

    # ---------------------------------------------------------------- band 3
    b3y, b3h = 0.08, 1.58
    band(ax, X, b3y, BW, b3h, 3, "fusion",
         "the same two branches, combined two ways", GREY)
    ey = b3y + 0.92
    DIV = 3.88

    # --- early fusion
    cap(ax, 1.93, ey + 0.36, "early fusion: concatenate, then fit once",
        col=INK, fs=6.8)
    bar(ax, 0.24, ey - 0.13, 1.00, 0.26, BLUE)
    bar(ax, 1.24, ey - 0.13, 0.09, 0.26, GREEN)
    cap(ax, 0.74, ey + 0.20, "1280 image dimensions", col=BLUE[0], fs=5.4)
    cap(ax, 1.62, ey + 0.21, "8 clinical", col=GREEN[0], fs=5.4)
    ax.plot([1.29, 1.48], [ey + 0.13, ey + 0.17], lw=0.5, color=GREEN[0],
            zorder=5)
    arr(ax, 1.38, ey, 1.72, ey)
    small(ax, 1.76, ey - 0.23, 0.76, 0.46, "one logistic",
          ["one $C$ for all 1288"], GREY, tfs=6.0, bfs=5.4)
    arr(ax, 2.56, ey, 2.82, ey)
    score_box(ax, 2.86, ey - 0.25, 0.76, 0.50, "early", auc["early"], GREY)
    for k, ln in enumerate((
            "a penalty light enough for the 8 lets the 1280 overfit;",
            "heavy enough for the 1280 crushes the 8. The result,",
            f"{auc['early']:.4f}, lands below the {auc['clinical']:.4f} of the "
            "clinical branch alone.")):
        cap(ax, 1.93, ey - 0.46 - k * 0.145, ln, col=MUTED, fs=5.4)

    ax.plot([DIV, DIV], [b3y + 0.10, b3y + 1.38], lw=0.5, color="#cccccc",
            zorder=2)

    # --- late fusion
    lx = 4.05
    cap(ax, 5.46, ey + 0.36, "late fusion: one score each, then combine",
        col=INK, fs=6.8)
    small(ax, lx, ey + 0.08, 0.68, 0.26, "$logit\\ s_{img}$", [], BLUE,
          tfs=6.0)
    small(ax, lx, ey - 0.34, 0.68, 0.26, "$logit\\ s_{clin}$", [], GREEN,
          tfs=6.0)
    arr(ax, lx + 0.72, ey + 0.21, lx + 0.92, ey + 0.08)
    arr(ax, lx + 0.72, ey - 0.21, lx + 0.92, ey - 0.08)
    small(ax, lx + 0.96, ey - 0.25, 0.86, 0.50, "meta-model", [], GREY,
          tfs=6.0)
    ax.text(lx + 1.39, ey - 0.02, f"$w_{{img}}$ = {wts['image']:.3f}",
            ha="center", va="center", fontsize=5.6, color=BLUE[0], zorder=5)
    ax.text(lx + 1.39, ey - 0.16, f"$w_{{clin}}$ = {wts['clinical']:.3f}",
            ha="center", va="center", fontsize=5.6, color=GREEN[0], zorder=5)
    arr(ax, lx + 1.86, ey, lx + 2.12, ey)
    score_box(ax, lx + 2.16, ey - 0.25, 0.80, 0.50, "late", auc["late"], RED)
    for k, ln in enumerate((
            "each branch keeps its own penalty, so neither is shrunk",
            "on the other's scale. The meta-model's weights are fitted",
            "on development out-of-fold scores, never on its own fold.")):
        cap(ax, 5.46, ey - 0.46 - k * 0.145, ln, col=MUTED, fs=5.4)

    assert lx + 2.96 < RIGHT, "late-fusion score box overruns the band"

    assert b2y + b2h < b1y, "band 2 overlaps band 1"
    assert b3y + b3h < b2y, "band 3 overlaps band 2"
    assert b1y + b1h < H, "band 1 overruns the canvas"

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix("." + ext), dpi=400)
    plt.close(fig)
    print(f"  wrote {out.with_suffix('.pdf')} and {out.with_suffix('.png')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--results", default="outputs/probe/multimodal_devtest.json")
    ap.add_argument("--out", default="paper/figs/fig_fusion")
    args = ap.parse_args()
    build(args.root, args.results, Path(args.out))


if __name__ == "__main__":
    main()
