"""Do the shipped segmentation masks encode the pathology label?

    python scripts/run_mask_leak_audit.py

Control B already showed that mask geometry alone scores 0.9602 on ThyroidXL,
above the radiologist's own TI-RADS (0.9287). That said a leak exists but not
what it is, and "nodule shape is diagnostic" is a perfectly respectable reading
of it -- irregular and lobulated margins really are malignancy signs, and they
really are visible in a contour.

This audit separates those two readings. It reduces each mask to interpretable
shape scalars, finds which one carries the leak, and then applies three tests
that biology should fail and annotation leakage should pass.

    1. MAGNITUDE. A single scalar that beats the full radiologist assessment
       is already hard to explain clinically. Margin irregularity is one of
       five ACR TI-RADS criteria, and the published sensitivity/specificity of
       an irregular margin is nowhere near AUC 0.98.

    2. WITHIN-STRATUM. Hold TI-RADS fixed. Among patients the radiologist
       graded identically -- margin included -- a purely biological shape
       feature has already been largely spent. Anything left is information
       the annotation has and the radiologist did not.

    3. INDEPENDENT COHORT. Run the identical measurement on TN3K, a different
       public cohort with different annotators. If smooth-versus-irregular
       margin is a 0.98 discriminator of thyroid malignancy, it is one there
       too. If the effect is confined to one release, it belongs to that
       release's annotation process, not to thyroid cancer.

WHAT IT FINDS, so the conclusion is not buried in output:

    ThyroidXL solidity (area / convex hull area)   test 0.9864   train 0.9844
    ... within TI-RADS 4 only (n=215)                            0.9942
    ... added on top of TI-RADS                      chi2 320, p = 1.4e-71
    TN3K solidity, same code                                     0.5808

So the effect does not survive a change of annotator, and it is strongest
exactly where the radiologist said there was nothing to tell apart. The
measurement does not establish intent and this script does not claim any: it
establishes that in this release a contour predicts pathology better than the
image, the radiologist, or any published model of either.

WHY IT MATTERS BEYOND THIS REPO. The current ThyroidXL SOTA feeds a
segmentation-masked image as its second branch. If those masks are ground
truth at inference time, its headline is reading an annotation that already
encodes the answer. Whether that survives deployment depends on whether its
test-time masks are predicted instead -- which cannot be settled from the
data, only from the paper.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from PIL import Image
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src import schema as S

SHAPE = ["solidity", "extent", "circularity", "ellipse_iou",
         "taller_than_wide", "area_frac", "perimeter"]


def shape_of(mask: np.ndarray) -> dict | None:
    """Interpretable shape scalars for the largest connected contour."""
    m = mask.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 10 or len(c) < 5:
        return None
    per = cv2.arcLength(c, True)
    hull = cv2.contourArea(cv2.convexHull(c))
    x, y, w, h = cv2.boundingRect(c)

    canvas = np.zeros_like(m)
    cv2.ellipse(canvas, cv2.fitEllipse(c), 1, -1)
    inter = int(np.logical_and(canvas, m).sum())
    union = int(np.logical_or(canvas, m).sum())

    return {
        # area / convex-hull area. 1.0 = perfectly convex, lower = notched.
        "solidity": area / hull if hull else np.nan,
        "extent": area / (w * h) if w * h else np.nan,
        "circularity": 4 * np.pi * area / per ** 2 if per else np.nan,
        "ellipse_iou": inter / union if union else np.nan,
        "taller_than_wide": h / w if w else np.nan,
        "area_frac": area / m.size,
        "perimeter": per,
    }


def auc_free(y, v) -> float:
    """AUC without committing to a direction -- we are measuring leak size."""
    a = roc_auc_score(y, v)
    return float(max(a, 1 - a))


def thyroidxl(split: str, root: str, masks_root: str) -> pd.DataFrame:
    from src import data as D
    df = D.load_thyroidxl(root, split)
    rows = []
    for r in df.itertuples(index=False):
        iid = getattr(r, S.IMAGE_ID)
        mp = Path(masks_root) / split / "masks" / iid
        if not mp.exists():
            continue
        s = shape_of(np.asarray(Image.open(mp)) > 0)
        if s is None:
            continue
        s.update(pid=getattr(r, S.PATIENT_ID), y=getattr(r, S.LABEL),
                 tirads=getattr(r, S.TIRADS))
        rows.append(s)
    t = pd.DataFrame(rows)
    agg = {c: "mean" for c in SHAPE}
    agg.update(y="first", tirads="first")
    return t.groupby("pid").agg(**{k: (k, v) for k, v in agg.items()})


def tn3k(root: str) -> pd.DataFrame:
    lab = pd.read_csv(Path(root) / "label4test.csv", header=None,
                      names=["f", "y"])
    rows = []
    for f, y in lab.itertuples(index=False):
        p = Path(root) / "test-mask" / f
        if not p.exists():
            continue
        # TN3K ships JPEG masks, so threshold rather than test for non-zero.
        s = shape_of(np.asarray(Image.open(p).convert("L")) > 127)
        if s is None:
            continue
        s["y"] = y
        rows.append(s)
    return pd.DataFrame(rows)


def boot_auc_ci(y, v, n=2000, seed=0):
    """Percentile bootstrap CI for a direction-free AUC."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    v = np.asarray(v, dtype=float)
    idx = np.arange(len(y))
    vals = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        vals.append(auc_free(y[s], v[s]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi), np.asarray(vals)


def report(name: str, t: pd.DataFrame, out: dict) -> None:
    y = t["y"].to_numpy()
    print(f"\n=== {name}: n={len(t)}, prevalence {y.mean():.4f}")
    block = {}
    for c in SHAPE:
        v = t[c].to_numpy(dtype=float)
        if not np.isfinite(v).all() or np.std(v) == 0:
            continue
        block[c] = round(auc_free(y, v), 4)
        print(f"   {c:18s} AUC {block[c]:.4f}   "
              f"benign {v[y == 0].mean():.4f}  malignant {v[y == 1].mean():.4f}")
    out[name] = block


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--masks", default="data/thyroidxl_masks")
    ap.add_argument("--tn3k", default="data/tn3k_raw")
    ap.add_argument("--out", default="outputs/probe/mask_leak_audit.json")
    args = ap.parse_args()

    out: dict = {}
    tabs = {}
    for split in ("train", "test"):
        t = thyroidxl(split, args.root, args.masks)
        tabs[split] = t
        report(f"ThyroidXL {split}", t, out)

    if Path(args.tn3k).exists():
        report("TN3K test (independent annotators)", tn3k(args.tn3k), out)
    else:
        print("\n   TN3K not present; the cross-cohort control is the one that "
              "distinguishes annotation from biology, so run it when you can.")

    # Test 2: hold the radiologist fixed.
    t = tabs["test"]
    y = t["y"].to_numpy()
    sol = t["solidity"].to_numpy(dtype=float)
    print("\n=== solidity WITHIN each TI-RADS stratum (ThyroidXL test)")
    strata = {}
    for tr, d in t.groupby("tirads"):
        if d["y"].nunique() < 2:
            print(f"   TR{int(tr)}  n={len(d):4d}  pos={int(d['y'].sum()):3d}  "
                  f"(single class, no AUC)")
            continue
        a = auc_free(d["y"].to_numpy(), d["solidity"].to_numpy(dtype=float))
        strata[f"TR{int(tr)}"] = round(a, 4)
        print(f"   TR{int(tr)}  n={len(d):4d}  pos={int(d['y'].sum()):3d}  "
              f"AUC {a:.4f}")
    out["within_tirads_solidity"] = strata

    TH = np.column_stack([(t["tirads"].to_numpy() >= k).astype(float)
                          for k in (3, 4, 5)])

    def ll(M):
        Z = StandardScaler().fit_transform(M)
        m = LogisticRegression(max_iter=5000, C=1e6).fit(Z, y)
        p = np.clip(m.predict_proba(Z)[:, 1], 1e-9, 1 - 1e-9)
        return float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())

    chi = 2 * (ll(np.column_stack([TH, sol])) - ll(TH))
    p = float(stats.chi2.sf(chi, 1))
    out["solidity_over_tirads"] = {"chi2": round(chi, 2), "p": p}
    print(f"\n   solidity added on top of TI-RADS: chi2 {chi:.1f}, p {p:.3e}")
    print(f"   TI-RADS alone AUC {roc_auc_score(y, t['tirads']):.4f}  "
          f"vs solidity alone {auc_free(y, sol):.4f}")

    # Test 1, made formal. Two comparisons the claim rests on:
    #   (i) solidity vs TI-RADS on the SAME patients -> paired, so DeLong.
    #  (ii) solidity in ThyroidXL vs in TN3K -> different patients, so DeLong
    #       does not apply and the difference is bootstrapped instead.
    from src.metrics import delong_test
    # Orient both so that higher means more malignant; solidity runs the other
    # way, hence the negation.
    a, b, z, pv = delong_test(y, -sol, t["tirads"].to_numpy(dtype=float))
    out["delong_solidity_vs_tirads"] = {
        "auc_solidity": round(a, 4), "auc_tirads": round(b, 4),
        "z": round(float(z), 3), "p": float(pv)}
    print(f"\n=== DeLong, solidity vs TI-RADS on the same 739 patients")
    print(f"   solidity {a:.4f} vs TI-RADS {b:.4f}   z = {z:+.3f}, p = {pv:.3e}")

    lo, hi, xl_boot = boot_auc_ci(y, sol)
    out["solidity_ci_thyroidxl_test"] = [round(lo, 4), round(hi, 4)]
    print(f"   ThyroidXL solidity AUC {auc_free(y, sol):.4f} "
          f"[{lo:.4f}, {hi:.4f}]")

    if Path(args.tn3k).exists():
        tn = tn3k(args.tn3k)
        yt = tn["y"].to_numpy()
        vt = tn["solidity"].to_numpy(dtype=float)
        lo2, hi2, tn_boot = boot_auc_ci(yt, vt, seed=1)
        out["solidity_ci_tn3k"] = [round(lo2, 4), round(hi2, 4)]
        print(f"   TN3K      solidity AUC {auc_free(yt, vt):.4f} "
              f"[{lo2:.4f}, {hi2:.4f}]")
        k = min(len(xl_boot), len(tn_boot))
        diff = xl_boot[:k] - tn_boot[:k]
        dlo, dhi = np.percentile(diff, [2.5, 97.5])
        out["solidity_cohort_difference"] = {
            "estimate": round(float(auc_free(y, sol) - auc_free(yt, vt)), 4),
            "ci": [round(float(dlo), 4), round(float(dhi), 4)]}
        print(f"   difference {auc_free(y, sol) - auc_free(yt, vt):+.4f} "
              f"[{dlo:+.4f}, {dhi:+.4f}]  "
              f"{'-- excludes 0' if dlo > 0 else '-- includes 0'}")

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
