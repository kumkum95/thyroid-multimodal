"""Image + clinical fusion, with no mask anywhere in the input.

    python scripts/run_multimodal.py

The companion audit showed that the shipped lesion masks carry the pathology
label in their outline, so any model that consumes one at inference is scoring
partly on the annotation. This script asks the question that survives that
finding: once the mask is removed, does the ultrasound image add anything to
what the clinic already knows about the patient?

WHAT GOES IN, AND WHAT MUST NOT

    image      frozen ImageNet features of the unmodified frame, patient-mean
    exogenous  age, sex -- independent of the pixels
    endogenous TIRADS -- a radiologist read it off the same pixels

    never      the lesion mask (it leaks; that is the companion paper)
    never      FNAC, histopathology, the conclusion field (they are the label)

The exogenous/endogenous split is the point. Image + TIRADS is partly circular,
because the grade was derived from the image: a gain there may only mean the
network rediscovered what the radiologist already wrote down. Image + age + sex
is the clean question, and it is the one reported first.

FUSION

Two schemes, because the dimensions are wildly unequal (1280 against 8) and
concatenation alone would let the image swamp the clinic:

    early   concatenate standardised features, one logistic regression
    late    a logistic meta-model over the two base scores, stacked properly:
            an inner CV inside each outer training fold produces the scores the
            meta-model is fitted on, so no fold ever sees its own prediction

Every score is patient-level, grouped so no patient spans folds, and pooled
out-of-fold before the AUC is taken -- the same protocol as the audit, so the
numbers are directly comparable to the image-only 0.7776 and TIRADS 0.9287
reported there.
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
from src.baselines import CONFIGS, FeatureSpec, to_patient_level
from src.metrics import bootstrap_auc_ci, delong_test

FOLDS = 5
SEED = 0


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _fit_predict(Xtr, ytr, Xte, C):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=C).fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def oof_scores(X, y, *, C, folds=FOLDS, seed=SEED):
    """Out-of-fold probabilities, one row per patient."""
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    out = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups=np.arange(len(y))):
        out[te] = _fit_predict(X[tr], y[tr], X[te], C)
    return out


def oof_late_fusion(Xi, Xc, y, *, Ci, Cc, folds=FOLDS, seed=SEED):
    """Stacking done properly: the meta-model never sees its own fold.

    Inside each outer training fold an inner CV produces base scores; the meta
    logistic regression is fitted on those, then applied to the outer test fold
    using base models refitted on the whole outer training fold.
    """
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    out = np.zeros(len(y))
    for tr, te in cv.split(Xi, y, groups=np.arange(len(y))):
        inner = StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                     random_state=seed + 1)
        mi = np.zeros(len(tr))
        mc = np.zeros(len(tr))
        for itr, ite in inner.split(Xi[tr], y[tr], groups=np.arange(len(tr))):
            mi[ite] = _fit_predict(Xi[tr][itr], y[tr][itr], Xi[tr][ite], Ci)
            mc[ite] = _fit_predict(Xc[tr][itr], y[tr][itr], Xc[tr][ite], Cc)
        meta = LogisticRegression(max_iter=2000, C=1.0).fit(
            np.column_stack([_logit(mi), _logit(mc)]), y[tr])

        si = _fit_predict(Xi[tr], y[tr], Xi[te], Ci)
        sc_ = _fit_predict(Xc[tr], y[tr], Xc[te], Cc)
        out[te] = meta.predict_proba(
            np.column_stack([_logit(si), _logit(sc_)]))[:, 1]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--split", default="test")
    ap.add_argument("--cache", default="outputs/probe/cache")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--c-image", type=float, default=0.1)
    ap.add_argument("--c-clin", type=float, default=1.0)
    ap.add_argument("--out", default="outputs/probe/multimodal.json")
    args = ap.parse_args()

    cache = Path(args.cache)
    img = np.load(cache / f"none_{args.image_size}.npy")
    ids = json.loads((cache / f"none_{args.image_size}_ids.json").read_text())

    from src import data as D
    df = D.load_thyroidxl(args.root, args.split)
    pts = to_patient_level(df).set_index(S.PATIENT_ID).reindex(ids).reset_index()
    assert len(pts) == len(ids) == len(img), "cached order does not match"
    assert pts[S.LABEL].notna().all(), "a cached patient has no label"

    y = pts[S.LABEL].to_numpy(dtype=int)
    print(f"  {len(y)} patients, prevalence {y.mean():.4f}, "
          f"image features {img.shape[1]}-d")
    print("  mask is not an input to anything below\n")

    # Clinical blocks. The spec is fitted on the same patients it transforms,
    # which is honest here only because it learns nothing but centring and
    # medians; nothing label-aware is fitted outside the CV.
    clin = {}
    for name, fields in CONFIGS.items():
        clin[name] = FeatureSpec.fit(pts, fields).transform(pts)

    res = {"n_patients": int(len(y)), "prevalence": round(float(y.mean()), 4),
           "note": "no mask in any input", "auc": {}, "delong": {}}
    scores = {}

    def record(key, s):
        """Store a score vector and print its AUC. Intervals come later, on
        the few rows that carry an argument, because 2000 resamples per arm
        would dominate the runtime for numbers nobody reads."""
        scores[key] = s
        a = float(roc_auc_score(y, s))
        res["auc"][key] = round(a, 4)
        print(f"  {key:34s} {a:.4f}")
        return a

    print("  single modality")
    # The grade as the clinic writes it: an ordinal score, nothing fitted.
    # This is the row the companion audit reports, and it beats the fitted
    # version below because fitting four thermometer weights on 739 patients
    # costs more than the extra flexibility buys.
    record("TIRADS as recorded (no fitting)",
           pts[S.TIRADS].to_numpy(dtype=float))
    record("clinical: age+sex (M1)", oof_scores(clin["M1"], y, C=args.c_clin))
    record("clinical: TIRADS (M0)", oof_scores(clin["M0"], y, C=args.c_clin))
    record("clinical: age+sex+TIRADS (M2)",
           oof_scores(clin["M2"], y, C=args.c_clin))
    record("image only", oof_scores(img, y, C=args.c_image))

    print("\n  early fusion (concatenate)")
    for name in ("M1", "M0", "M2"):
        X = np.hstack([StandardScaler().fit_transform(img),
                       StandardScaler().fit_transform(clin[name])])
        record(f"early: image + {name}", oof_scores(X, y, C=args.c_image))

    print("\n  late fusion (stacked, inner CV)")
    for name in ("M1", "M0", "M2"):
        record(f"late: image + {name}",
               oof_late_fusion(img, clin[name], y,
                               Ci=args.c_image, Cc=args.c_clin))

    # The three questions worth asking of this table.
    print("\n  DeLong, paired on the same 739 patients")
    pairs = [
        ("late: image + M1", "clinical: age+sex (M1)",
         "does the image add over demographics?"),
        ("late: image + M2", "clinical: TIRADS (M0)",
         "does the whole thing beat the radiologist's grade?"),
        ("late: image + M2", "clinical: age+sex+TIRADS (M2)",
         "does the image add over all clinical data?"),
        ("late: image + M2", "TIRADS as recorded (no fitting)",
         "does it beat the grade exactly as the clinic writes it?"),
        ("late: image + M2", "early: image + M2",
         "is late fusion worth the trouble over concatenation?"),
    ]
    for a, b, q in pairs:
        aa, bb, z, p = delong_test(y, scores[a], scores[b])
        res["delong"][f"{a} vs {b}"] = {
            "auc_a": round(float(aa), 4), "auc_b": round(float(bb), 4),
            "z": round(float(z), 3), "p": float(p), "question": q,
        }
        print(f"    {q}")
        print(f"      {aa:.4f} vs {bb:.4f}   z = {z:+.2f}   p = {p:.3g}")

    print("\n  95% CI, 2000-sample bootstrap")
    res["ci"] = {}
    for key in ("TIRADS as recorded (no fitting)", "image only",
                "clinical: age+sex+TIRADS (M2)", "late: image + M2"):
        point, lo, hi = bootstrap_auc_ci(y, scores[key])[:3]
        res["ci"][key] = [round(float(point), 4), round(float(lo), 4),
                          round(float(hi), 4)]
        print(f"    {key:34s} {point:.4f}  [{lo:.4f}, {hi:.4f}]")

    rng = np.random.default_rng(1)
    perm = [roc_auc_score(rng.permutation(y),
                          scores["late: image + M2"]) for _ in range(5)]
    res["label_permutation_check"] = round(float(np.mean(perm)), 4)
    print(f"\n  label-permutation check (want ~0.50)  {np.mean(perm):.4f}")

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
