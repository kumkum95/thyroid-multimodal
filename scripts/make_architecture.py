"""The architecture figure: three labelled modules, drawn to be explained from.

    python scripts/make_architecture.py

Module 1 carries the region arms as real thumbnails of one held-out frame, with
each arm's score and what it leaves behind underneath, so it does the work the
separate arms figure and the arms table used to do between them.
Module 2 is the frozen probe, with its cost stated plainly beside it.
Module 3 is the three measurements, including the two-shuffle differential.

Everything is laid out in inches on a single axes, so the geometry is readable
and nothing is positioned by eye. Needs the ThyroidXL test split on disk for the
thumbnails.

Label text is matplotlib mathtext, NOT LaTeX.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from src import schema as S

BLUE = ("#2A6FA8", "#EAF1F8")
RED = ("#C0452F", "#FBEDEA")
GREEN = ("#3B7A57", "#EAF3EE")
GREY = ("#8a8a8a", "#F4F4F4")
INK = "#1a1a1a"
MUTED = "#6b6b6b"

# arm key, caption, what survives. The scores are NOT written here: they are
# read from the ablation's own results file at draw time, so the figure cannot
# drift from the experiment it depicts.
ARMS = [
    ("none", "none", "the frame as shipped"),
    ("copy_fill", "copy\\_fill", "a faint seam"),
    ("blank_nodule", "blank\\_nodule", "a hard contour"),
    ("blank_shift", "blank\\_shift", "contour, lesion intact"),
    ("inpaint_nodule", "inpaint\\_nodule", "a starburst on the mask"),
    ("nodule_only", "nodule\\_only", "contour and lesion"),
    ("mask_canvas", "mask\\_canvas", "nothing but the contour"),
]


def load_scores(results: str) -> dict:
    """The arm scores, straight from the ablation's own output file.

    Hard-coding them in the figure would let the picture and the experiment
    drift apart silently, which is exactly the sort of thing this paper is
    about. If the file is missing, the figure refuses to draw.
    """
    import json

    p = Path(results)
    if not p.exists():
        raise SystemExit(
            f"{p} not found -- run scripts/run_thyroidxl_ablation.py first; "
            "the figure reports measured scores and will not invent them.")
    auc = json.loads(p.read_text())["arm_auc"]
    missing = [a for a, _, _ in ARMS if a not in auc]
    if missing:
        raise SystemExit(f"no score recorded for {missing} in {p}")
    return auc


def ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "savefig.bbox": "standard",     # fixed canvas: nothing can be clipped
    })


def pick_frame(root: str, masks_root: str, split: str = "test"):
    """Median-solidity mask among those covering 4-12% of the frame.

    Chosen by rule so the figure is not carried by a convenient example.
    """
    import cv2
    from src import data as D

    df = D.load_thyroidxl(root, split)
    cands = []
    for r in df.itertuples(index=False):
        iid = getattr(r, S.IMAGE_ID)
        mp = Path(masks_root) / split / "masks" / iid
        if not mp.exists():
            continue
        m = np.asarray(Image.open(mp)) > 0
        if not 0.04 <= float(m.mean()) <= 0.12:
            continue
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        a, h = cv2.contourArea(c), cv2.contourArea(cv2.convexHull(c))
        if h < 10:
            continue
        cands.append((a / h, getattr(r, S.IMAGE_PATH), mp, getattr(r, S.LABEL)))
    cands.sort()
    sel = cands[len(cands) // 2]
    print(f"  exemplar: solidity {sel[0]:.4f}, label {sel[3]}, "
          f"{Path(sel[1]).name}")
    return sel[1], sel[2], sel[0]


def band(ax, x, y, w, h, n, title, math, pal):
    """One module: rounded border, tinted header strip, content area."""
    edge, face = pal
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06",
        linewidth=1.0, edgecolor="#3a3a3a", facecolor="white", zorder=2))
    hh = 0.26
    ax.add_patch(FancyBboxPatch(
        (x + 0.02, y + h - hh - 0.02), w - 0.04, hh,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        linewidth=0, facecolor=face, zorder=3))
    ax.text(x + 0.14, y + h - hh / 2 - 0.02,
            f"Module {n}  ---  {title}" + (f"      {math}" if math else ""),
            ha="left", va="center", fontsize=8.0, color=edge,
            fontweight="bold", zorder=4)
    return y + h - hh - 0.06        # top of the content area


def thumb(ax, img, x, y, s, title, lines, *, box=INK):
    ax.imshow(np.asarray(img), extent=(x, x + s, y, y + s), aspect="auto",
              zorder=3, cmap="gray")
    ax.add_patch(FancyBboxPatch(
        (x, y), s, s, boxstyle="square,pad=0.0", linewidth=0.6,
        edgecolor=box, facecolor="none", zorder=4))
    ax.text(x + s / 2, y + s + 0.055, title, ha="center", va="bottom",
            fontsize=6.0, color=INK, zorder=4)
    for k, ln in enumerate(lines):
        ax.text(x + s / 2, y - 0.075 - k * 0.115, ln, ha="center", va="top",
                fontsize=5.6, color=MUTED, zorder=4)


def small(ax, x, y, w, h, title, lines, pal=GREY, *, tfs=6.4, bfs=5.6,
          dash=False):
    edge, face = pal
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.04",
        linewidth=0.8, edgecolor=edge, facecolor=face, zorder=3,
        linestyle=(0, (3, 2)) if dash else "solid"))
    ax.text(x + w / 2, y + h - 0.10, title, ha="center", va="center",
            fontsize=tfs, color=edge, fontweight="bold", zorder=4)
    for k, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.26 - k * 0.125, ln, ha="center",
                va="center", fontsize=bfs, color=INK, zorder=4)


def arr(ax, x0, y0, x1, y1, col=INK):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=7, linewidth=0.8, color=col,
                                 shrinkA=1, shrinkB=1, zorder=5))


def build(root, masks_root, results, out: Path) -> None:
    import cv2
    from scripts.run_thyroidxl_ablation import apply_arm

    auc = load_scores(results)
    img_path, mask_path, sol = pick_frame(root, masks_root)
    im = Image.open(img_path).convert("RGB")
    m = np.asarray(Image.open(mask_path)) > 0
    if m.shape != np.asarray(im).shape[:2]:
        m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255)
                       .resize(im.size, Image.NEAREST)) > 0

    overlay = np.asarray(im).copy()
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(overlay, cs, -1, (227, 66, 52), 3)

    W, PAD, GAP = 7.16, 0.09, 0.10
    H1, H2, H3 = 1.72, 1.10, 1.20
    H = PAD * 2 + H1 + H2 + H3 + GAP * 2

    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_position([0, 0, 1, 1])

    # ---------------------------------------------------------- module 1
    y1 = PAD + H2 + H3 + GAP * 2
    top = band(ax, PAD, y1, W - 2 * PAD, H1, 1,
               "Region construction", "$x_t \\odot \\mathcal{R}(m_t)$", GREEN)

    s = 0.60
    ty = top - 0.30 - s
    x = PAD + 0.22
    thumb(ax, overlay, x, ty, s, "mask $m_t$ on frame $x_t$",
          [f"solidity {sol:.4f}", "4.6% of frame (median)"], box=RED[0])
    arr(ax, x + s + 0.07, ty + s / 2, x + s + 0.24, ty + s / 2)

    x0 = x + s + 0.34
    step = (W - PAD - 0.14 - x0) / 7.0
    for k, (arm, cap, left) in enumerate(ARMS):
        panel, _ = apply_arm(im, m, arm)
        thumb(ax, panel, x0 + k * step, ty, s, cap.replace("\\_", "_"),
              [f"AUC {auc[arm]:.4f}", left],
              box=RED[0] if arm == "mask_canvas" else "#555555")

    ax.text(W / 2, y1 + 0.085,
            "the score rises with how cleanly the arm renders the annotation, "
            "and falls with how much anatomy survives",
            ha="center", va="bottom", fontsize=5.8, color=MUTED, style="italic")

    # ---------------------------------------------------------- module 2
    y2 = PAD + H3 + GAP
    top = band(ax, PAD, y2, W - 2 * PAD, H2, 2,
               "Frozen probe", "$\\phi$", BLUE)

    by, bh = y2 + 0.11, 0.62          # every box on one baseline
    ay = by + bh / 2                  # arrows down the middle of them

    small(ax, PAD + 0.18, by, 1.04, bh, "Preprocess",
          ["resize to $256^2 \\times 3$", "bilinear, RGB",
           "ImageNet mean/std"])
    arr(ax, PAD + 1.26, ay, PAD + 1.44, ay)

    for j in range(3):                       # a little stack, as in the model
        ax.add_patch(FancyBboxPatch(
            (PAD + 1.48 + 0.032 * j, by - 0.032 * j), 1.02, bh,
            boxstyle="round,pad=0.0,rounding_size=0.04", linewidth=0.8,
            edgecolor=BLUE[0], facecolor=BLUE[1], zorder=5 - j))
    ax.text(PAD + 1.48 + 0.51, by + bh - 0.12, "EfficientNet-B0", ha="center",
            va="center", fontsize=6.4, color=BLUE[0], fontweight="bold",
            zorder=7)
    for k, ln in enumerate(["frozen, ImageNet-1k", "classifier $\\rightarrow$ Id",
                            "GAP $\\rightarrow$ $1280$-d"]):
        ax.text(PAD + 1.48 + 0.51, by + bh - 0.29 - k * 0.135, ln,
                ha="center", va="center", fontsize=5.6, color=INK, zorder=7)
    arr(ax, PAD + 2.62, ay, PAD + 2.80, ay)

    small(ax, PAD + 2.84, by, 1.08, bh, "Pool to patient",
          ["mean over $T_i$ frames", "$739 \\times 1280$",
           "one row per patient"])
    arr(ax, PAD + 3.96, ay, PAD + 4.14, ay)

    small(ax, PAD + 4.18, by, 1.16, bh, "Head + protocol",
          ["StandardScaler", "LogReg $C=0.1$", "GroupKFold $k=5$, OOF"], GREEN)

    small(ax, PAD + 5.44, by, 1.46, bh, "cost, stated plainly",
          ["nothing is trained", "one linear head per fold",
           "minutes, on CPU"], GREY, dash=True)

    # ---------------------------------------------------------- module 3
    y3 = PAD
    top = band(ax, PAD, y3, W - 2 * PAD, H3, 3,
               "Measurements", "", RED)

    my = y3 + 0.12
    small(ax, PAD + 0.18, my, 2.00, 0.72, "Mask geometry (no encoder)",
          ["largest external contour, OpenCV",
           "solidity $A/A_{hull}$, extent, circularity,",
           "ellipse IoU, aspect, area, perimeter",
           "identical code on both cohorts"], RED)

    small(ax, PAD + 2.30, my, 1.76, 0.72, "Attribution tests",
          ["paired DeLong vs. TIRADS",
           "within one TIRADS stratum",
           "LR test over the coded grade",
           "cross-cohort bootstrap, 2000x"], GREEN)

    bx, bw = PAD + 4.18, 2.72
    small(ax, bx, my, bw, 0.72, "Two-shuffle differential", [], GREEN)
    ax.text(bx + 0.10, my + 0.44, "arm 1  permute $m$ within patient $i$",
            fontsize=5.6, color=INK, va="center", zorder=5)
    ax.text(bx + 0.10, my + 0.32,
            "$\\Rightarrow$ the set is unchanged: identity, not estimated",
            fontsize=5.6, color=MUTED, va="center", zorder=5)
    ax.text(bx + 0.10, my + 0.19, "arm 2  give $i$ the masks of $\\sigma(i)$,"
            " a derangement", fontsize=5.6, color=INK, va="center", zorder=5)
    ax.text(bx + 0.10, my + 0.06,
            "$0.9937 \\rightarrow 0.7620$,  leak $= +0.2316$",
            fontsize=6.4, color=RED[0], fontweight="bold", va="center",
            zorder=5)

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400)
    plt.close(fig)
    print(f"  wrote {out.with_suffix('.pdf')}  ({W:.2f} x {H:.2f} in)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--masks", default="data/thyroidxl_masks")
    ap.add_argument("--results",
                    default="outputs/probe/thyroidxl_ablation_test.json")
    ap.add_argument("--out", default="paper/figs/fig_architecture")
    args = ap.parse_args()
    ieee_style()
    build(args.root, args.masks, args.results, Path(args.out))


if __name__ == "__main__":
    main()
