"""The two diagrams for the paper, drawn in the house style of the group's
earlier conference papers: coloured rounded stage boxes, a left-to-right flow,
bracket labels for the level a stage operates at.

    python scripts/make_arch_figure.py

fig_pipeline  the measurement pipeline, full page width. There is no trained
              architecture in this paper -- that is the point of it -- so the
              diagram documents the instrument, with every size on it.

fig_shuffle   the two-shuffle differential, one column wide. Arm 1 is the
              control the field runs and arm 2 is the one that moves the label;
              the picture is the argument, so it is worth a figure of its own.

Neither needs data. Label text is matplotlib mathtext, NOT LaTeX: no \\emph, no
\\!, and underscores are written plainly because nothing goes through TeX.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Stage fills, kept pale so black text stays legible and the figure survives
# greyscale printing; the edge colour carries the identity, not the fill.
BLUE = ("#2A6FA8", "#E8F0F7")      # the frozen encoder
RED = ("#C0452F", "#FBECE9")       # anything that touches the annotation
GREEN = ("#3B7A57", "#EAF3EE")     # measurement and scoring
GREY = ("#6b6b6b", "#F2F2F2")      # inputs and plumbing
INK = "#1a1a1a"
MUTED = "#6b6b6b"


def ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 6.0,
        "mathtext.fontset": "dejavuserif",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def box(ax, x, y, w, h, title, lines, pal=GREY, *, tfs=6.5, bfs=5.5,
        dy=0.052, lw=0.8):
    edge, face = pal
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.015",
        linewidth=lw, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top",
            fontsize=tfs, color=edge, fontweight="bold", zorder=3)
    for k, s in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.035 - (k + 1) * dy - 0.012, s,
                ha="center", va="top", fontsize=bfs, color=INK, zorder=3)


def arrow(ax, x0, y0, x1, y1, *, col=INK, rad=0.0, lw=0.8):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7.0,
        linewidth=lw, color=col, zorder=4,
        connectionstyle=f"arc3,rad={rad}", shrinkA=1.5, shrinkB=1.5))


def bracket(ax, x0, x1, y, label):
    ax.plot([x0, x1], [y, y], lw=0.6, color=MUTED, zorder=1)
    for xx in (x0, x1):
        ax.plot([xx, xx], [y - 0.018, y], lw=0.6, color=MUTED, zorder=1)
    ax.text((x0 + x1) / 2, y + 0.012, label, ha="center", va="bottom",
            fontsize=6.0, color=MUTED, style="italic")


# --------------------------------------------------------------- figure one
def pipeline(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.16, 2.30))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    TOP, H = 0.455, 0.400
    BOT, HB = 0.015, 0.320

    box(ax, 0.000, TOP, 0.137, H, "Patient exam",
        ["$T_i$ frames $x_{i,t}$", "+ lesion masks $m_{i,t}$",
         "739 patients,", "2094 frames", "median 4.6% of frame"], GREY)

    box(ax, 0.157, TOP, 0.182, H, "Region arm (1 of 7)",
        ["none  |  nodule_only", "blank_nodule  |  copy_fill",
         "blank_shift (IoU 0.053)", "inpaint_nodule (Telea)",
         "mask_canvas: mask alone"], RED)

    box(ax, 0.359, TOP, 0.139, H, "Preprocess",
        ["resize $256 \\times 256$", "bilinear, RGB 3 ch",
         "ImageNet mean/std", "identical for every arm"], GREY)

    box(ax, 0.518, TOP, 0.152, H, "Frozen encoder",
        ["EfficientNet-B0", "torchvision, ImageNet", "no thyroid training",
         "classifier $\\rightarrow$ Identity"], BLUE)

    box(ax, 0.690, TOP, 0.140, H, "Patient pooling",
        ["mean over the $T_i$", "frames of patient $i$", "",
         "$739 \\times 1280$"], GREY)

    box(ax, 0.850, TOP, 0.150, H, "Head + protocol",
        ["StandardScaler", "LogReg $C\\!=\\!0.1$, 2000 it", "GroupKFold $k=5$",
         "OOF pooled ROC-AUC"], GREEN)

    y = TOP + H / 2
    for x0, x1 in [(0.137, 0.157), (0.339, 0.359), (0.498, 0.518),
                   (0.670, 0.690), (0.830, 0.850)]:
        arrow(ax, x0, y, x1, y)
    ax.text(0.508, TOP + H + 0.030, "$256^2 \\times 3$", ha="center",
            va="bottom", fontsize=5.6, color=INK)
    ax.text(0.680, TOP + H + 0.030, "1280-d", ha="center", va="bottom",
            fontsize=5.6, color=INK)

    bracket(ax, 0.000, 0.670, 0.955, "frame level")
    bracket(ax, 0.690, 1.000, 0.955, "patient level")

    # The geometry branch never reaches the encoder.
    box(ax, 0.157, BOT, 0.282, HB, "Mask geometry (no encoder)",
        ["largest external contour, OpenCV",
         "solidity $A/A_{hull}$, extent, circularity,",
         "ellipse IoU, aspect, area, perimeter",
         "mean per patient; TN3K cut at 127"],
        RED, tfs=6.2, bfs=5.4, dy=0.058)

    box(ax, 0.459, BOT, 0.246, HB, "Attribution tests",
        ["paired DeLong vs. TIRADS",
         "within one TIRADS stratum",
         "LR test over the grade",
         "cross-cohort bootstrap, 2000x"],
        GREEN, tfs=6.2, bfs=5.4, dy=0.058)

    box(ax, 0.725, BOT, 0.275, HB, "Two-shuffle differential",
        ["image $\\oplus$ mask, $2560$-d (Fig. 2)",
         "arm 1 within patient: identity",
         "arm 2 between patients, 20 draws",
         "the difference is the leak"], GREEN, tfs=6.2, bfs=5.4, dy=0.058)

    yb = BOT + HB / 2
    arrow(ax, 0.439, yb, 0.459, yb)
    arrow(ax, 0.705, yb, 0.725, yb)
    arrow(ax, 0.0685, TOP, 0.0685, yb, col=MUTED)
    arrow(ax, 0.0685, yb, 0.157, yb, col=MUTED)
    ax.text(0.082, TOP - 0.075, "masks only", ha="left", va="top",
            fontsize=5.6, color=MUTED)
    arrow(ax, 0.745, TOP, 0.835, BOT + HB, col=MUTED, rad=-0.18)
    ax.text(0.905, TOP - 0.070, "pooled features", ha="center", va="top",
            fontsize=5.6, color=MUTED)

    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400)
    plt.close(fig)
    print(f"  wrote {out.with_suffix('.pdf')}")


# --------------------------------------------------------------- figure two
def shuffle(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def patient(x, y, w, h, name, masks, lab, pal):
        edge, face = pal
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
            linewidth=0.8, edgecolor=edge, facecolor=face, zorder=2))
        ax.text(x + w / 2, y + h - 0.022, name, ha="center", va="top",
                fontsize=5.8, color=edge, fontweight="bold", zorder=3)
        ax.text(x + w / 2, y + h - 0.082, masks, ha="center", va="top",
                fontsize=5.6, color=INK, zorder=3)
        ax.text(x + w / 2, y + 0.016, lab, ha="center", va="bottom",
                fontsize=5.6, color=INK, zorder=3)

    # ---- arm 1
    ax.text(0.0, 0.985, "Arm 1  the control in current use",
            fontsize=6.3, color=INK, fontweight="bold", va="top")
    ax.text(0.0, 0.930, "permute masks among the frames of one patient",
            fontsize=5.6, color=MUTED, va="top")

    patient(0.000, 0.700, 0.300, 0.165, "patient $i$",
            "$m_1\\ m_2\\ m_3$", "label $y_i$", GREY)
    patient(0.420, 0.700, 0.300, 0.165, "patient $i$",
            "$m_3\\ m_1\\ m_2$", "label $y_i$", GREY)
    arrow(ax, 0.300, 0.7825, 0.420, 0.7825)
    ax.text(0.360, 0.800, "$\\pi$", ha="center", va="bottom", fontsize=6.0)

    ax.text(0.745, 0.7825, "the set of masks\nis unchanged, so\nthe pooled "
            "feature is\nbit-for-bit equal", fontsize=5.5, color=INK,
            va="center", ha="left")
    ax.add_patch(FancyBboxPatch(
        (0.000, 0.580), 1.000, 0.085,
        boxstyle="round,pad=0.004,rounding_size=0.012", linewidth=0.8,
        edgecolor=GREY[0], facecolor="#FFFFFF", zorder=2))
    ax.text(0.5, 0.6225, "the label never moves  $\\Rightarrow$  "
            "$\\Delta$AUC $= 0$, by construction",
            ha="center", va="center", fontsize=5.9, color=INK, zorder=3)

    # ---- arm 2
    ax.text(0.0, 0.520, "Arm 2  the control that detects the leak",
            fontsize=6.3, color=RED[0], fontweight="bold", va="top")
    ax.text(0.0, 0.465, "give patient $i$ the masks of patient $\\sigma(i)$, "
            "$\\sigma$ a derangement", fontsize=5.6, color=MUTED, va="top")

    patient(0.000, 0.235, 0.300, 0.165, "patient $i$",
            "$m_1\\ m_2\\ m_3$", "label $y_i$", GREY)
    patient(0.420, 0.235, 0.300, 0.165, "patient $i$",
            "masks of $\\sigma(i)$", "label $y_i$", RED)
    arrow(ax, 0.300, 0.3175, 0.420, 0.3175, col=RED[0])
    ax.text(0.360, 0.335, "$\\sigma$", ha="center", va="bottom", fontsize=6.0,
            color=RED[0])

    ax.text(0.745, 0.3175, "the contour now\nbelongs to a\nstranger, and so\n"
            "does its label", fontsize=5.5, color=INK, va="center", ha="left")

    ax.add_patch(FancyBboxPatch(
        (0.000, 0.015), 1.000, 0.175,
        boxstyle="round,pad=0.004,rounding_size=0.012", linewidth=0.9,
        edgecolor=RED[0], facecolor=RED[1], zorder=2))
    ax.text(0.5, 0.150, "aligned 0.9937   $\\rightarrow$   shuffled 0.7620 "
            "$\\pm$ 0.0124", ha="center", va="center", fontsize=6.0,
            color=INK, zorder=3)
    ax.text(0.5, 0.085, "leak $=$ arm 1 $-$ arm 2 $= +0.2316$ ROC-AUC",
            ha="center", va="center", fontsize=6.4, color=RED[0],
            fontweight="bold", zorder=3)
    ax.text(0.5, 0.036, "image-only is 0.7776, so what survives is $-0.0156$",
            ha="center", va="center", fontsize=5.5, color=MUTED, zorder=3)

    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400)
    plt.close(fig)
    print(f"  wrote {out.with_suffix('.pdf')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figs")
    args = ap.parse_args()
    ieee_style()
    d = Path(args.out)
    d.mkdir(parents=True, exist_ok=True)
    pipeline(d / "fig_pipeline")
    shuffle(d / "fig_shuffle")


if __name__ == "__main__":
    main()
