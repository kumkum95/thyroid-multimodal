"""How much of a mask branch's value is the label it carries?

    python scripts/run_shuffle_differential.py

RCAF reports that shuffling ThyroidXL's masks costs its model 0.0010 AUC, and
reads that as evidence it does not depend on mask integrity. The inference does
not follow, because of the level at which the shuffle is defined. Masks are
permuted among the frames of each test patient -- and every one of those masks
carries that patient's own label. The permutation destroys spatial alignment
and leaves the mask->label association untouched.

A control that never moves the label cannot detect a label leak. This script
runs the control that does: masks are permuted ACROSS patients, so a patient is
scored with a stranger's contour.

TWO ARMS, AND WHY BOTH ARE NEEDED

    within-patient   alignment destroyed, label preserved  -> localisation value
    between-patient  alignment destroyed, label destroyed  -> localisation + leak
    difference                                             -> the leak

The difference is the measurement. A between-patient shuffle on its own is
confounded: on an honest dataset it would also drop, because it destroys
localisation too. Only the pair separates the two.

WHAT THIS SCRIPT DOES AND DOES NOT MEASURE. It fuses at the FEATURE level --
the image embedding concatenated with an embedding of the bare mask -- because
both matrices are already cached, which makes the between-patient arm free. At
feature level the mask branch never sees the image, so there is no alignment to
destroy and the within-patient arm is not merely weak but EXACTLY the identity:

    a patient's score is the mean of its frames' features, and permuting a
    patient's masks among its own frames leaves that SET unchanged, so the
    pooled mask feature is bit-for-bit identical.

That is worth stating as a result rather than an aside. For any patient-pooled
model with a separate mask branch, a within-patient mask permutation has
exactly zero power against a mask-shape shortcut, by construction. It is not a
weak control; it is a no-op.

What is NOT measured here is the localisation term, which needs pixel-level
fusion (a mask composited into the image before embedding) and therefore new
embedding passes. Run run_thyroidxl_ablation.py for that half.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src import schema as S


def grouped_auc(X: np.ndarray, y: np.ndarray, folds: int = 5) -> float:
    """OOF-pooled AUC, one row per patient, same protocol as the other probes."""
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups=np.arange(len(y))):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return float(roc_auc_score(y, oof))


def load_arm(cache: Path, arm: str, size: int) -> tuple[np.ndarray, list[str]]:
    X = np.load(cache / f"{arm}_{size}.npy")
    ids = json.loads((cache / f"{arm}_{size}_ids.json").read_text())
    return X, ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--split", default="test")
    ap.add_argument("--cache", default="outputs/probe/cache")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="outputs/probe/shuffle_differential.json")
    args = ap.parse_args()

    cache = Path(args.cache)
    img, img_ids = load_arm(cache, "none", args.image_size)
    msk, msk_ids = load_arm(cache, "mask_canvas", args.image_size)

    # The two caches must describe the same patients in the same order, or the
    # "unshuffled" baseline is itself a shuffle.
    assert img_ids == msk_ids, "cached patient orders differ between arms"

    from src import data as D
    df = D.load_thyroidxl(args.root, args.split)
    y = df.groupby(S.PATIENT_ID)[S.LABEL].first().reindex(img_ids).to_numpy()
    assert not np.isnan(y.astype(float)).any(), "label missing for a cached patient"

    n = len(y)
    print(f"  {n} patients, prevalence {y.mean():.4f}, "
          f"{img.shape[1]}-d image + {msk.shape[1]}-d mask")

    out: dict = {"n_patients": int(n), "prevalence": round(float(y.mean()), 4)}

    a_img = grouped_auc(img, y, args.folds)
    a_msk = grouped_auc(msk, y, args.folds)
    fused = np.hstack([img, msk])
    a_fused = grouped_auc(fused, y, args.folds)
    out.update(image_only=round(a_img, 4), mask_only=round(a_msk, 4),
               fused=round(a_fused, 4))
    print(f"\n  image only                      {a_img:.4f}")
    print(f"  mask only                       {a_msk:.4f}")
    print(f"  fused (image + mask)            {a_fused:.4f}")

    # The control RCAF did not run: a patient keeps its image and is given
    # someone else's contour. A derangement, so nobody keeps their own.
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(args.seeds):
        while True:
            perm = rng.permutation(n)
            if not (perm == np.arange(n)).any():
                break
        vals.append(grouped_auc(np.hstack([img, msk[perm]]), y, args.folds))
    vals = np.asarray(vals)
    out["fused_between_patient_shuffle"] = {
        "mean": round(float(vals.mean()), 4),
        "std": round(float(vals.std()), 4),
        "min": round(float(vals.min()), 4),
        "max": round(float(vals.max()), 4),
        "seeds": int(args.seeds),
    }
    print(f"  fused, masks shuffled BETWEEN   {vals.mean():.4f} "
          f"+/- {vals.std():.4f}  (min {vals.min():.4f}, max {vals.max():.4f})")

    # The within-patient arm is not run because it cannot differ. Asserting it
    # is cheaper and stronger than measuring it: patient-level pooling means a
    # within-patient permutation of masks returns the identical feature matrix.
    out["fused_within_patient_shuffle"] = {
        "value": round(a_fused, 4),
        "note": "exactly the identity under patient-level mean pooling; "
                "not estimated, proved",
    }
    print(f"  fused, masks shuffled WITHIN    {a_fused:.4f}  "
          f"(identity by construction, not measured)")

    leak = a_fused - vals.mean()
    out["leak"] = {
        "estimate": round(float(leak), 4),
        "definition": "fused minus fused-with-between-patient-shuffled-masks",
    }
    out["mask_contribution_over_image"] = round(float(a_fused - a_img), 4)
    out["residual_after_shuffle"] = round(float(vals.mean() - a_img), 4)

    print(f"\n  mask's total contribution over image   {a_fused - a_img:+.4f}")
    print(f"  what survives a between-patient shuffle {vals.mean() - a_img:+.4f}")
    print(f"  LEAK (lost when the label moves)        {leak:+.4f}")

    # Harness check. If permuted labels do not land near 0.50, nothing above
    # means anything.
    rng = np.random.default_rng(1)
    perms = [grouped_auc(fused, rng.permutation(y), args.folds) for _ in range(5)]
    out["label_permutation_check"] = round(float(np.mean(perms)), 4)
    print(f"\n  label-permutation check (want ~0.50)    {np.mean(perms):.4f}")

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
