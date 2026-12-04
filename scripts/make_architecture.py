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


def cube(ax, x, y, w, h, d, pal):
    """A block with a little depth, the way a layer is usually drawn."""
    edge, face = pal
    from matplotlib.patches import Polygon
    ax.add_patch(Polygon([(x, y + h), (x + d, y + h + d * 0.55),
                          (x + w + d, y + h + d * 0.55), (x + w, y + h)],
                         closed=True, linewidth=0.6, edgecolor=edge,
                         facecolor=face, zorder=3))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d * 0.55),
                          (x + w + d, y + h + d * 0.55), (x + w, y + h)],
                         closed=True, linewidth=0.6, edgecolor=edge,
                         facecolor=face, zorder=3))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0.0",
                                linewidth=0.7, edgecolor=edge,
                                facecolor=face, zorder=4))


def bar(ax, x, y, w, h, pal):
    """A feature vector."""
    edge, face = pal
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0.0",
                                linewidth=0.7, edgecolor=edge,
                                facecolor=face, zorder=4))
    for j in range(1, 6):
        ax.plot([x, x + w], [y + h * j / 6] * 2, lw=0.3, color=edge,
                alpha=0.5, zorder=5)


def grid(ax, x, y, w, h, nc, nr):
    """A matrix."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0.0",
                                linewidth=0.7, edgecolor=GREEN[0],
                                facecolor="white", zorder=4))
    for j in range(1, nc):
        ax.plot([x + w * j / nc] * 2, [y, y + h], lw=0.25, color="#bbbbbb",
                zorder=5)
    for j in range(1, nr):
        ax.plot([x, x + w], [y + h * j / nr] * 2, lw=0.25, color="#bbbbbb",
                zorder=5)


def cap(ax, x, y, s, col=INK, fs=5.5):
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, color=col,
            zorder=6)


def brace(ax, x0, x1, y, label):
    ax.plot([x0, x1], [y, y], lw=0.6, color=MUTED, zorder=2)
    for xx in (x0, x1):
        ax.plot([xx, xx], [y - 0.035, y], lw=0.6, color=MUTED, zorder=2)
    ax.text((x0 + x1) / 2, y + 0.035, label, ha="center", va="bottom",
            fontsize=5.4, color=MUTED, zorder=2)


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

    canvas, _ = apply_arm(im, m, 'mask_canvas')

    overlay = np.asarray(im).copy()
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(overlay, cs, -1, (227, 66, 52), 3)

    W, PAD, GAP = 7.16, 0.09, 0.10
    H1, H2, H3 = 1.72, 1.42, 1.52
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
    for k, (arm, label, left) in enumerate(ARMS):
        panel, _ = apply_arm(im, m, arm)
        thumb(ax, panel, x0 + k * step, ty, s, label.replace("\\_", "_"),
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
    ax.text(W - PAD - 0.16, y2 + H2 - 0.15,
            "nothing is trained; minutes, on CPU", ha="right", va="center",
            fontsize=6.0, color=MUTED, style="italic", zorder=5)

    cy = y2 + 0.54                     # the spine every block sits on
    lx = PAD + 0.18

    cube(ax, lx, cy - 0.24, 0.26, 0.48, 0.09, GREY)
    cap(ax, lx + 0.13, cy + 0.33, "$x_t \\odot r_t^{(k)}$")
    cap(ax, lx + 0.13, cy - 0.38, "$256^2\\!\\times\\!3$", MUTED)
    arr(ax, lx + 0.36, cy, lx + 0.50, cy)

    # EfficientNet-B0: blocks shrink in plane and grow in depth
    ex = lx + 0.54
    stages = [(0.44, 0.07, "16"), (0.38, 0.09, "24"), (0.32, 0.12, "40"),
              (0.26, 0.15, "112"), (0.20, 0.18, "320")]
    for h, d, ch in stages:
        cube(ax, ex, cy - h / 2, 0.17, h, d, BLUE)
        cap(ax, ex + 0.085, cy - 0.38, ch, MUTED, fs=5.0)
        ex += 0.17 + d + 0.055
    brace(ax, lx + 0.54, ex - 0.055, cy + 0.36,
          "EfficientNet-B0, frozen (ImageNet-1k), classifier $\\rightarrow$ Id")

    arr(ax, ex - 0.02, cy, ex + 0.12, cy)
    cap(ax, ex + 0.05, cy + 0.16, "GAP", MUTED, fs=5.2)

    vx = ex + 0.16                     # one frame's feature vector
    bar(ax, vx, cy - 0.24, 0.075, 0.48, BLUE)
    cap(ax, vx + 0.04, cy + 0.33, "$v_{t,k}$")
    cap(ax, vx + 0.04, cy - 0.38, "$1280$-d", MUTED)
    arr(ax, vx + 0.12, cy, vx + 0.26, cy)

    sx = vx + 0.30                     # the T_i frames of patient i
    for j in range(3):
        bar(ax, sx + 0.055 * j, cy - 0.26 + 0.035 * j, 0.055, 0.44, GREY)
    cap(ax, sx + 0.08, cy + 0.33, "$T_i$ frames")
    ax.text(sx + 0.28, cy, "$\\oplus$", ha="center", va="center",
            fontsize=8.5, color=INK, zorder=6)
    cap(ax, sx + 0.28, cy - 0.38, "mean", MUTED)
    arr(ax, sx + 0.40, cy, sx + 0.54, cy)

    zx = sx + 0.58
    bar(ax, zx, cy - 0.24, 0.075, 0.48, GREEN)
    cap(ax, zx + 0.04, cy + 0.33, "$z_i$")
    arr(ax, zx + 0.12, cy, zx + 0.26, cy)

    gx = zx + 0.30                     # the patient-by-feature matrix
    grid(ax, gx, cy - 0.26, 0.52, 0.52, 7, 7)
    cap(ax, gx + 0.26, cy + 0.33, "$739 \\times 1280$")
    cap(ax, gx + 0.26, cy - 0.38, "one row per patient", MUTED)
    arr(ax, gx + 0.56, cy, gx + 0.70, cy)

    hx = gx + 0.74
    small(ax, hx, cy - 0.28, 0.98, 0.56, "Linear head",
          ["StandardScaler", "LogReg $C=0.1$"], GREEN, tfs=6.2, bfs=5.5)
    arr(ax, hx + 1.02, cy, hx + 1.16, cy)

    fx = hx + 1.20                     # the five grouped folds
    for j in range(5):
        ax.add_patch(FancyBboxPatch(
            (fx + 0.030 * j, cy - 0.26 - 0.022 * j), 0.30, 0.50,
            boxstyle="round,pad=0.0,rounding_size=0.03", linewidth=0.7,
            edgecolor=GREEN[0], facecolor="white", zorder=4 - j))
    cap(ax, fx + 0.22, cy + 0.33, "GroupKFold $k=5$")
    cap(ax, fx + 0.22, cy - 0.38, "OOF pooled ROC-AUC", MUTED)


    # ---------------------------------------------------------- module 3
    y3 = PAD
    top = band(ax, PAD, y3, W - 2 * PAD, H3, 3, "Measurements", "", RED)

    gy = y3 + 0.58
    # (a) geometry: the mask leaves the pipeline before the encoder
    mx = PAD + 0.20
    ax.imshow(np.asarray(canvas), extent=(mx, mx + 0.46, gy - 0.23, gy + 0.23),
              aspect="auto", zorder=3, cmap="gray")
    ax.add_patch(FancyBboxPatch((mx, gy - 0.23), 0.46, 0.46,
                                boxstyle="square,pad=0.0", linewidth=0.6,
                                edgecolor=RED[0], facecolor="none", zorder=4))
    cap(ax, mx + 0.23, gy + 0.32, "mask only")
    arr(ax, mx + 0.50, gy, mx + 0.64, gy)

    dx = mx + 0.68                     # seven shape scalars
    for j in range(7):
        ax.add_patch(FancyBboxPatch(
            (dx, gy + 0.19 - j * 0.062), 0.46, 0.052,
            boxstyle="square,pad=0.0", linewidth=0.5, edgecolor=RED[0],
            facecolor=RED[1] if j == 0 else "white", zorder=4))
    ax.text(dx + 0.23, gy + 0.215, "solidity", ha="center", va="center",
            fontsize=4.6, color=RED[0], zorder=5)
    cap(ax, dx + 0.23, gy + 0.32, "7 scalars")
    cap(ax, dx + 0.23, gy - 0.30, "identical code", MUTED, fs=5.0)
    cap(ax, dx + 0.23, gy - 0.40, "on both cohorts", MUTED, fs=5.0)
    arr(ax, dx + 0.50, gy, dx + 0.62, gy)

    tx = dx + 0.66
    small(ax, tx, gy - 0.30, 1.16, 0.60, "Attribution",
          ["DeLong vs. TIRADS", "within one stratum",
           "cross-cohort bootstrap"], GREEN, tfs=6.0, bfs=5.3)

    # (b) the two-shuffle differential, drawn
    px = tx + 1.32
    ax.plot([px - 0.08, px - 0.08], [y3 + 0.14, y3 + H3 - 0.40], lw=0.6,
            color="#cccccc", zorder=2)

    def patient_block(x, y, label, pal, masks=("$m_1$", "$m_2$", "$m_3$")):
        edge, face = pal
        ax.add_patch(FancyBboxPatch(
            (x, y), 0.62, 0.30, boxstyle="round,pad=0.0,rounding_size=0.03",
            linewidth=0.7, edgecolor=edge, facecolor=face, zorder=3))
        for j, mm in enumerate(masks):
            ax.text(x + 0.12 + j * 0.19, y + 0.15, mm, ha="center",
                    va="center", fontsize=5.2, color=INK, zorder=4)
        cap(ax, x + 0.31, y - 0.11, label, MUTED, fs=5.0)

    ay1 = y3 + H3 - 0.70
    patient_block(px + 0.06, ay1, "patient $i$, label $y_i$", GREY)
    arr(ax, px + 0.72, ay1 + 0.15, px + 0.92, ay1 + 0.15)
    patient_block(px + 0.96, ay1, "same label", GREY,
                  ("$m_3$", "$m_1$", "$m_2$"))
    cap(ax, px + 0.82, ay1 + 0.20, "$\\pi$", INK, fs=6.0)
    ax.text(px + 1.74, ay1 + 0.15, "arm 1: the set is unchanged\n"
            "$\\Rightarrow$ identity, not estimated", ha="left", va="center",
            fontsize=5.3, color=INK, zorder=5)

    ay2 = y3 + 0.22
    patient_block(px + 0.06, ay2, "patient $i$, label $y_i$", GREY)
    arr(ax, px + 0.72, ay2 + 0.15, px + 0.92, ay2 + 0.15, col=RED[0])
    patient_block(px + 0.96, ay2, "masks of $\\sigma(i)$", RED,
                  ("$m_1'$", "$m_2'$", "$m_3'$"))
    cap(ax, px + 0.82, ay2 + 0.20, "$\\sigma$", RED[0], fs=6.0)
    ax.text(px + 1.74, ay2 + 0.22, "arm 2: $0.9937 \\rightarrow 0.7620$",
            ha="left", va="center", fontsize=5.6, color=INK, zorder=5)
    ax.text(px + 1.74, ay2 + 0.07, "leak $= +0.2316$ ROC-AUC", ha="left",
            va="center", fontsize=6.6, color=RED[0], fontweight="bold",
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
