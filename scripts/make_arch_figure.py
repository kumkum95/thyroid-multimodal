"""The measurement pipeline, drawn with every size and hyper-parameter on it.

    python scripts/make_arch_figure.py

There is no trained architecture in this paper -- that is the point of it -- so
the figure documents the instrument instead: what enters, what each arm does to
a frame, the exact tensor shapes through a frozen encoder, how frames become one
row per patient, and the three measurements that read off the result.

Needs no data. It is a diagram, so it regenerates anywhere.

Label text is matplotlib mathtext, NOT LaTeX: no \\emph, no \\!, and underscores
are written plainly because the strings are never passed through TeX.

Colours are the two validated hues already used in fig_solidity (CVD dE 18.1
protan, normal-vision dE 26.5). Every box is also distinguished by position and
by its own text, so the figure survives greyscale printing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ACCENT = "#2A6FA8"     # the frozen encoder and the scoring protocol
WARN = "#C0452F"       # the arms, one of which deletes every ultrasound pixel
INK = "#1a1a1a"
GREY = "#6b6b6b"
FACE = "#f4f4f4"
EDGE = "#9a9a9a"

TITLE_FS = 6.3
BODY_FS = 5.3
ARROW_FS = 5.3
LINE_DY = 0.0350      # keep 8 lines inside a 0.315-high box


def ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 6.0,
        "mathtext.fontset": "dejavuserif",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def box(ax, x, y, w, h, title, lines, *, edge=EDGE, face=FACE, tcol=INK,
        lw=0.7):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
        linewidth=lw, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x + w / 2, y + h - 0.026, title, ha="center", va="top",
            fontsize=TITLE_FS, color=tcol, fontweight="bold", zorder=3)
    for k, s in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.070 - k * LINE_DY, s, ha="center",
                va="top", fontsize=BODY_FS, color=GREY, zorder=3)


def arrow(ax, x0, y0, x1, y1, *, col=INK, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6.0,
        linewidth=0.7, color=col, zorder=4,
        connectionstyle=f"arc3,rad={rad}", shrinkA=1.0, shrinkB=1.0))


def build(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.16, 2.56))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    TOP, H = 0.545, 0.355          # the probe path
    BOT, HB = 0.025, 0.345         # the two auxiliary measurements

    box(ax, 0.000, TOP, 0.133, H, "Cohort",
        ["ThyroidXL test:", "739 patients,", "2094 frames,",
         "1 mask per frame", "(TN3K: 614 images,", "masks only)"])

    box(ax, 0.150, TOP, 0.152, H, "Region arm",
        ["one of 7, per frame", "none", "blank_nodule", "blank_shift",
         "nodule_only", "inpaint_nodule", "copy_fill", "mask_canvas"],
        edge=WARN)

    box(ax, 0.319, TOP, 0.139, H, "Preprocess",
        ["resize $256 \\times 256$", "bilinear, RGB 3 ch",
         "ImageNet mean/std", "mask canvases take",
         "the identical transform"])

    box(ax, 0.475, TOP, 0.152, H, "Encoder (frozen)",
        ["EfficientNet-B0", "torchvision,", "ImageNet weights",
         "no thyroid training", "classifier replaced", "by Identity"],
        edge=ACCENT, tcol=ACCENT, lw=1.0)

    box(ax, 0.644, TOP, 0.152, H, "Pool to patient",
        ["mean over the $T_i$", "frames of patient $i$", "",
         "$739 \\times 1280$", "one row per patient"])

    box(ax, 0.813, TOP, 0.187, H, "Head and protocol",
        ["StandardScaler", "LogisticRegression", "$C = 0.1$, 2000 iter",
         "StratifiedGroupKFold", "$k = 5$, seed 0",
         "out-of-fold pooled AUC"], edge=ACCENT)

    y = TOP + H / 2
    for x0, x1 in [(0.133, 0.150), (0.302, 0.319), (0.458, 0.475),
                   (0.627, 0.644), (0.796, 0.813)]:
        arrow(ax, x0, y, x1, y)

    # Tensor shapes go ABOVE the lane; between the boxes there is no room.
    for xc, lab in [(0.4665, "$256^2 \\times 3$"), (0.6355, "1280-d")]:
        ax.text(xc, TOP + H + 0.015, lab, ha="center", va="bottom",
                fontsize=ARROW_FS, color=INK)

    box(ax, 0.000, BOT, 0.228, HB, "Shape descriptors",
        ["no encoder, no pixel values",
         "largest external contour (OpenCV)",
         "solidity $= A/A_{hull}$, extent,",
         "circularity $4 \\pi A/P^2$,",
         "ellipse IoU, aspect ratio,",
         "area fraction, perimeter",
         "mean over the patient's frames",
         "TN3K masks thresholded at 127"])

    box(ax, 0.256, BOT, 0.206, HB, "Attribution tests",
        ["vs. TIRADS on the same 739",
         "patients: paired DeLong",
         "within one TIRADS stratum alone",
         "LR test over thermometer TIRADS",
         "cross-cohort: 2000x bootstrap",
         "direction-free $\\max(a, 1-a)$"])

    box(ax, 0.490, BOT, 0.222, HB, "Two-shuffle differential",
        ["concat [image | mask], $2560$-d",
         "arm 1: permute within patient $i$",
         "$\\Rightarrow$ identical matrix (proved)",
         "arm 2: masks of patient $\\sigma(i)$,",
         "$\\sigma$ a derangement; 20 draws",
         "reported as mean $\\pm$ s.d."])

    box(ax, 0.750, BOT, 0.250, HB, "Reported quantities",
        ["mask-only vs. image-only AUC",
         "leak $=$ arm1 $-$ arm2 $= +0.2316$",
         "label-permutation check $\\approx 0.49$",
         "patient-level scores throughout",
         "no patient in two folds"])

    yb = BOT + HB / 2
    arrow(ax, 0.228, yb, 0.256, yb)
    arrow(ax, 0.462, yb, 0.490, yb, col=GREY)
    arrow(ax, 0.712, yb, 0.750, yb)

    # Masks branch out of the cohort and bypass the encoder entirely.
    arrow(ax, 0.0665, TOP, 0.0665, BOT + HB, col=GREY)
    ax.text(0.078, (TOP + BOT + HB) / 2, "masks only,\nno pixel values",
            ha="left", va="center", fontsize=ARROW_FS, color=GREY)

    # Pooled features feed the differential; the protocol's score is reported.
    arrow(ax, 0.700, TOP, 0.601, BOT + HB, col=GREY, rad=-0.10)
    ax.text(0.664, (TOP + BOT + HB) / 2 + 0.012, "pooled features",
            ha="center", va="center", fontsize=ARROW_FS, color=GREY)
    arrow(ax, 0.9065, TOP, 0.875, BOT + HB, col=GREY)

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400)
    plt.close(fig)
    print(f"  wrote {out.with_suffix('.pdf')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figs/fig_pipeline")
    args = ap.parse_args()
    ieee_style()
    build(Path(args.out))


if __name__ == "__main__":
    main()
