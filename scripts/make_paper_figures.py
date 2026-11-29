"""Figures for the mask-leakage paper.

    python scripts/make_paper_figures.py

Fig. 1  The region arms on one real ThyroidXL frame, with the probe's score
        under each panel. Carries Table II visually: the arms are ordered by how
        cleanly each renders the annotation, and the score rises with it.

Fig. 2  Solidity by class on ThyroidXL and on TN3K, measured by identical code.
        This is the paper's claim in one picture -- separation in one cohort and
        none in the other, so the effect belongs to an annotation process rather
        than to thyroid anatomy.

Both are written to paper/figs/ as PDF (vector, for LaTeX) and PNG (to look at).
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
from PIL import Image

from src import schema as S

# Validated against scripts/validate_palette.js: CVD dE 18.1 (protan),
# normal-vision dE 26.5, both well clear of the floors. Class identity is also
# carried by x-position, so the figure survives greyscale printing.
BENIGN, MALIGNANT = "#2A6FA8", "#C0452F"

ARMS = [
    ("none", "(a) frame", "0.7776"),
    ("_overlay", "(b) mask outline", "--"),
    ("copy_fill", "(c) copy\\_fill", "0.8190"),
    ("blank_nodule", "(d) blank\\_nodule", "0.9146"),
    ("inpaint_nodule", "(e) inpaint\\_nodule", "0.9534"),
    ("mask_canvas", "(f) mask\\_canvas", "0.9957"),
]


def ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
    })


def pick_frame(root: str, masks_root: str, split: str = "test"):
    """A frame whose nodule is big enough to see and notched enough to matter.

    The figure should not be carried by an unusually convenient example, so the
    choice is made by rule: among masks covering 4-12% of the frame, take the
    one with median solidity inside that set rather than the most extreme.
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
        frac = float(m.mean())
        if not 0.04 <= frac <= 0.12:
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
    print(f"  frame: solidity {sel[0]:.4f}, label {sel[3]}, {Path(sel[1]).name}")
    return sel[1], sel[2]


def figure_arms(img_path: str, mask_path: Path, out: Path) -> None:
    from scripts.run_thyroidxl_ablation import apply_arm

    im = Image.open(img_path).convert("RGB")
    m = np.asarray(Image.open(mask_path)) > 0
    if m.shape != np.asarray(im).shape[:2]:
        m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255)
                       .resize(im.size, Image.NEAREST)) > 0

    fig, axes = plt.subplots(1, len(ARMS), figsize=(7.16, 1.62))
    for ax, (arm, label, auc) in zip(axes, ARMS):
        if arm == "_overlay":
            import cv2
            a = np.asarray(im).copy()
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(a, cs, -1, (255, 220, 0), 2)
            panel = Image.fromarray(a)
        else:
            panel, _ = apply_arm(im, m, arm)
        ax.imshow(np.asarray(panel), cmap="gray")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.5)
        cap = label.replace("\\_", "_")
        ax.set_xlabel(f"{cap}\nAUC {auc}" if auc != "--" else f"{cap}\n ",
                      fontsize=6.3, labelpad=2)
    fig.subplots_adjust(wspace=0.06)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400)
    plt.close(fig)
    print(f"  wrote {out.with_suffix('.pdf')}")


def figure_solidity(root: str, masks_root: str, tn3k: str, out: Path) -> None:
    from scripts.run_mask_leak_audit import auc_free, thyroidxl, tn3k as load_tn3k

    xl = thyroidxl("test", root, masks_root)
    tn = load_tn3k(tn3k)
    panels = [
        ("ThyroidXL (held-out)", xl["y"].to_numpy(),
         xl["solidity"].to_numpy(dtype=float)),
        ("TN3K (other annotators)", tn["y"].to_numpy(),
         tn["solidity"].to_numpy(dtype=float)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.15), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (title, y, v) in zip(axes, panels):
        for k, (lab, col) in enumerate([("benign", BENIGN),
                                        ("malignant", MALIGNANT)]):
            d = v[y == k]
            x = k + rng.uniform(-0.17, 0.17, d.size)
            ax.scatter(x, d, s=1.4, c=col, alpha=0.32, linewidths=0,
                       rasterized=True)
            ax.plot([k - 0.28, k + 0.28], [np.median(d)] * 2,
                    color="#1a1a1a", lw=1.1, zorder=3, solid_capstyle="butt")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["benign", "malignant"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(title, pad=3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.4, color="#dddddd", zorder=0)
        ax.set_axisbelow(True)
        ax.text(0.5, 0.045, f"AUC {auc_free(y, v):.4f}", transform=ax.transAxes,
                ha="center", fontsize=6.8,
                bbox=dict(fc="white", ec="#cccccc", lw=0.4, pad=1.6))
    axes[0].set_ylabel("mask solidity")
    axes[0].set_ylim(0.755, 1.015)
    fig.subplots_adjust(wspace=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=400)
    plt.close(fig)
    print(f"  wrote {out.with_suffix('.pdf')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--masks", default="data/thyroidxl_masks")
    ap.add_argument("--tn3k", default="data/tn3k_raw")
    ap.add_argument("--out", default="paper/figs")
    args = ap.parse_args()

    ieee_style()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    img, mask = pick_frame(args.root, args.masks)
    figure_arms(img, mask, out / "fig_arms")
    figure_solidity(args.root, args.masks, args.tn3k, out / "fig_solidity")


if __name__ == "__main__":
    main()
