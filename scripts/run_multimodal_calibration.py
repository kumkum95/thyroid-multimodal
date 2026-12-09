"""Is the fused model's probability usable, or only its ranking?

    python scripts/run_multimodal_calibration.py

AUC says the model orders patients well. It says nothing about whether a
printed 0.30 means a thirty per cent chance of malignancy, and that is the
number a clinician would actually act on.

The hard part here is not the model, it is the cohorts: development is 26.15
per cent malignant and the held-out split is 47.77. A probability fitted on the
first is systematically too low on the second, by construction, however good
the ranking is. So three conditions are reported, and the order matters:

    raw          dev-fitted probability, applied unchanged
    temperature  one scalar T fitted on development out-of-fold scores
    + prior      temperature, then a shift of
                 logit(pi_test) - logit(pi_dev) added to the logit

Only the first two are free of test knowledge. The third uses the test
prevalence, and whether that is legitimate depends on the deployment: a
clinic usually does know its own base rate, and a base rate is an
epidemiological fact rather than a label, so correcting for it is defensible --
but it is not the same thing as a model that transfers unaided, and the two are
kept apart below rather than quietly merged.

Thresholds are fixed on development and carried over. Choosing one on the test
cohort is the commonest way these papers overstate sensitivity.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src import schema as S
from src.baselines import CONFIGS, FeatureSpec, to_patient_level
from src.metrics import (expected_calibration_error, reliability_curve,
                         threshold_at_sensitivity)

FOLDS, SEED, BINS = 5, 0, 15


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _fit(X, y, C):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=2000, C=C).fit(sc.transform(X), y)
    return lambda Z: clf.predict_proba(sc.transform(Z))[:, 1]


def load_split(root, split, cache, size):
    X = np.load(Path(cache) / f"none_{size}.npy")
    ids = json.loads((Path(cache) / f"none_{size}_ids.json").read_text())
    got = json.loads((Path(cache) / "_split.json").read_text())["split"]
    if got != split:
        raise SystemExit(f"{cache} holds '{got}' features, not '{split}'")
    from src import data as D
    pts = (to_patient_level(D.load_thyroidxl(root, split))
           .set_index(S.PATIENT_ID).reindex(ids).reset_index())
    assert len(pts) == len(ids) == len(X)
    return X, pts, pts[S.LABEL].to_numpy(dtype=int)


def fused_scores(Xi_d, Xc_d, yd, Xi_t, Xc_t, Ci, Cc):
    """Late fusion, plus the development out-of-fold score of the fused model.

    The out-of-fold version is what temperature is fitted on; using the test
    scores for that would be fitting calibration on the cohort it is meant to
    be validated against.
    """
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    oof_i, oof_c = np.zeros(len(yd)), np.zeros(len(yd))
    for tr, te in cv.split(Xi_d, yd, groups=np.arange(len(yd))):
        oof_i[te] = _fit(Xi_d[tr], yd[tr], Ci)(Xi_d[te])
        oof_c[te] = _fit(Xc_d[tr], yd[tr], Cc)(Xc_d[te])

    meta = LogisticRegression(max_iter=2000, C=1.0).fit(
        np.column_stack([_logit(oof_i), _logit(oof_c)]), yd)

    # Development out-of-fold score of the fused model: an outer CV whose
    # meta-model is refitted inside each fold.
    fused_oof = np.zeros(len(yd))
    for tr, te in cv.split(Xi_d, yd, groups=np.arange(len(yd))):
        m = LogisticRegression(max_iter=2000, C=1.0).fit(
            np.column_stack([_logit(oof_i[tr]), _logit(oof_c[tr])]), yd[tr])
        fused_oof[te] = m.predict_proba(np.column_stack(
            [_logit(oof_i[te]), _logit(oof_c[te])]))[:, 1]

    si = _fit(Xi_d, yd, Ci)(Xi_t)
    sc_ = _fit(Xc_d, yd, Cc)(Xc_t)
    test = meta.predict_proba(np.column_stack([_logit(si), _logit(sc_)]))[:, 1]
    return fused_oof, test


def fit_temperature(y, p):
    """One scalar on the logit, chosen by negative log-likelihood."""
    z = _logit(p)

    def nll(t):
        q = np.clip(_sigmoid(z / t), 1e-9, 1 - 1e-9)
        return -float((y * np.log(q) + (1 - y) * np.log(1 - q)).sum())

    return float(minimize_scalar(nll, bounds=(0.05, 20.0),
                                 method="bounded").x)


def report(tag, y, p, thresholds, out):
    ece = expected_calibration_error(y, p, BINS)
    brier = brier_score_loss(y, p)
    pos = expected_calibration_error(y[y == 1], p[y == 1], BINS)
    neg = expected_calibration_error(y[y == 0], p[y == 0], BINS)
    row = {"ece": round(ece, 4), "brier": round(brier, 4),
           "ece_malignant": round(pos, 4), "ece_benign": round(neg, 4),
           "mean_predicted": round(float(p.mean()), 4),
           "observed": round(float(y.mean()), 4),
           # Stored per condition so the figure can draw the uncorrected and
           # corrected curves from the same run rather than from two.
           "reliability": reliability_curve(y, p, 10), "at": {}}
    print(f"\n  {tag}")
    print(f"    ECE {ece:.4f}   Brier {brier:.4f}   "
          f"mean predicted {p.mean():.4f} vs observed {y.mean():.4f}")
    print(f"    ECE by class: malignant {pos:.4f}, benign {neg:.4f}")
    for name, thr in thresholds.items():
        pred = (p >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        sens = tp / (tp + fn) if tp + fn else float("nan")
        spec = tn / (tn + fp) if tn + fp else float("nan")
        row["at"][name] = {"threshold": round(float(thr), 4),
                           "sensitivity": round(sens, 4),
                           "specificity": round(spec, 4)}
        print(f"    at {name:22s} (thr {thr:.3f})  "
              f"sens {sens:.4f}  spec {spec:.4f}")
    out[tag] = row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--dev-cache", default="outputs/probe/cache_train")
    ap.add_argument("--test-cache", default="outputs/probe/cache")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--c-image", type=float, default=0.1)
    ap.add_argument("--c-clin", type=float, default=1.0)
    ap.add_argument("--out", default="outputs/probe/multimodal_calibration.json")
    args = ap.parse_args()

    Xi_d, pd_, yd = load_split(args.root, "train", args.dev_cache, args.image_size)
    Xi_t, pt_, yt = load_split(args.root, "test", args.test_cache, args.image_size)
    spec = FeatureSpec.fit(pd_, CONFIGS["M2"])
    Xc_d, Xc_t = spec.transform(pd_), spec.transform(pt_)

    pi_d, pi_t = float(yd.mean()), float(yt.mean())
    print(f"  dev {len(yd)} patients at {pi_d:.4f} malignant")
    print(f"  test {len(yt)} patients at {pi_t:.4f} malignant")
    print(f"  prevalence ratio {pi_t / pi_d:.2f}x -- this is the whole problem")

    oof, test = fused_scores(Xi_d, Xc_d, yd, Xi_t, Xc_t,
                             args.c_image, args.c_clin)

    T = fit_temperature(yd, oof)
    shift = _logit(np.array([pi_t]))[0] - _logit(np.array([pi_d]))[0]
    print(f"\n  temperature fitted on dev out-of-fold: T = {T:.3f}")
    print(f"  prior-shift term: {shift:+.3f} on the logit")

    # Every threshold comes from development, never from test.
    fpr, tpr, thr = roc_curve(yd, oof)
    youden = float(thr[np.argmax(tpr - fpr)])
    sens90 = float(threshold_at_sensitivity(yd, oof, 0.90))
    thresholds = {"0.5": 0.5, "Youden (dev)": youden,
                  "sens>=0.90 (dev)": sens90}
    print(f"  thresholds from dev: Youden {youden:.3f}, "
          f"sens>=0.90 {sens90:.3f}")

    res = {"prevalence_dev": round(pi_d, 4), "prevalence_test": round(pi_t, 4),
           "temperature": round(T, 3), "prior_shift_logit": round(shift, 3),
           "thresholds_from_dev": {k: round(float(v), 4)
                                   for k, v in thresholds.items()},
           "conditions": {}}

    print("\n  development, out-of-fold (what calibration was fitted on)")
    report("dev OOF, raw", yd, oof, thresholds, res["conditions"])

    print("\n  held-out test")
    report("test, raw", yt, test, thresholds, res["conditions"])
    report("test, temperature", yt, _sigmoid(_logit(test) / T), thresholds,
           res["conditions"])
    report("test, temperature + prior shift", yt,
           _sigmoid(_logit(test) / T + shift), thresholds, res["conditions"])

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
