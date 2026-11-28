"""Can ThyroidXL's labels be predicted WITHOUT looking at the anatomy?

A frozen ImageNet EfficientNet-B0 that has never seen a thyroid scores 0.7776
on this cohort (patient-level, grouped CV). Two readings:

    (a) malignancy here is visually obvious, so generic texture features
        already separate it;
    (b) the cohort carries an acquisition shortcut -- something about HOW the
        images were captured or assembled correlates with the label.

Masks and caliper overlays were already controlled for and cleared. This script
tests a different family of shortcut: metadata that is not anatomy at all.

    geometry   frame height, width, area, aspect ratio
    volume     how many frames the patient has, and their total bytes
    exposure   global intensity mean/std/percentiles (scanner gain, preset)

`geometry+volume` contains NO pixel values whatsoever -- it would survive
replacing every image with noise of the same dimensions. If that set alone
beats chance by a wide margin, the 0.7776 cannot be read as clinical signal
without first subtracting this.

Single-feature AUCs are reported too, because a shortcut is only actionable if
you can name it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import schema as S

# Strictly no anatomy: these describe the file and the frame, not the tissue.
GEOM = ["n_frames", "h_mean", "w_mean", "area_mean", "aspect_mean",
        "h_nuniq", "w_nuniq", "bytes_mean", "bytes_sum"]
EXPO = ["int_mean", "int_std", "int_p5", "int_p50", "int_p95", "lit_frac"]


def frame_features(path: Path) -> dict:
    im = Image.open(path)
    w, h = im.size
    g = np.asarray(im.convert("L"))
    return {
        "h": h, "w": w, "area": h * w, "aspect": w / h,
        "bytes": path.stat().st_size,
        "int_mean": float(g.mean()), "int_std": float(g.std()),
        "int_p5": float(np.percentile(g, 5)),
        "int_p50": float(np.percentile(g, 50)),
        "int_p95": float(np.percentile(g, 95)),
        "lit_frac": float((g > 16).mean()),
    }


def build(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        f = frame_features(Path(getattr(r, S.IMAGE_PATH)))
        f[S.PATIENT_ID] = getattr(r, S.PATIENT_ID)
        f[S.LABEL] = getattr(r, S.LABEL)
        rows.append(f)
        if i % 500 == 0:
            print(f"    {i}/{len(df)} frames", flush=True)
    raw = pd.DataFrame(rows)

    g = raw.groupby(S.PATIENT_ID)
    out = pd.DataFrame({
        "n_frames": g.size(),
        "h_mean": g["h"].mean(), "w_mean": g["w"].mean(),
        "area_mean": g["area"].mean(), "aspect_mean": g["aspect"].mean(),
        "h_nuniq": g["h"].nunique(), "w_nuniq": g["w"].nunique(),
        "bytes_mean": g["bytes"].mean(), "bytes_sum": g["bytes"].sum(),
        **{c: g[c].mean() for c in EXPO},
        S.LABEL: g[S.LABEL].first(),
    })
    return out.reset_index()


def grouped_auc(X: np.ndarray, y: np.ndarray, folds: int) -> float:
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
    oof = np.zeros(len(y))
    groups = np.arange(len(y))      # one row per patient already
    for tr, te in cv.split(X, y, groups=groups):
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, C=0.1))
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--split", default="test")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="outputs/probe")
    args = ap.parse_args()

    from src import data as D
    df = D.load_thyroidxl(args.root, args.split)
    print(f"  {len(df)} frames, {df[S.PATIENT_ID].nunique()} patients", flush=True)

    tab = build(df)
    y = tab[S.LABEL].to_numpy()
    print(f"  {len(tab)} patients, prevalence {y.mean():.4f}")

    sets = {
        "geometry+volume (no pixels at all)": GEOM,
        "exposure only (global intensity)": EXPO,
        "all metadata": GEOM + EXPO,
        "n_frames alone": ["n_frames"],
    }
    results = {}
    for name, cols in sets.items():
        X = tab[cols].to_numpy(dtype=float)
        X = np.nan_to_num(X, posinf=0.0, neginf=0.0)
        results[name] = round(grouped_auc(X, y, args.folds), 4)
        print(f"  {name:38s} AUC {results[name]:.4f}", flush=True)

    singles = {}
    for c in GEOM + EXPO:
        v = np.nan_to_num(tab[c].to_numpy(dtype=float))
        if np.std(v) == 0:
            singles[c] = None
            continue
        a = roc_auc_score(y, v)
        singles[c] = round(float(max(a, 1 - a)), 4)   # direction-free
    print("\n  single-feature AUC (direction-free):")
    for c, a in sorted(singles.items(), key=lambda kv: -(kv[1] or 0)):
        print(f"    {c:14s} {a}")

    summary = {
        "cohort": "thyroidxl", "split": args.split,
        "probe": "non-anatomical metadata + logistic regression",
        "n_patients": int(len(tab)), "prevalence": round(float(y.mean()), 4),
        "image_probe_reference_auc": 0.7776,
        "feature_set_auc": results,
        "single_feature_auc": singles,
    }
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"thyroidxl_meta_probe_{args.split}.json").write_text(
        json.dumps(summary, indent=2))
    print("\n" + json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
