"""Image + clinical under the protocol a published model is judged by.

    python scripts/run_multimodal_devtest.py

Everything is fitted on the 3354 development patients and scored once on the
739 held-out patients. Nothing -- no threshold, no hyper-parameter, no fusion
weight -- is chosen by looking at the test cohort. The companion script
run_multimodal.py answers the same questions by cross-validation inside the
test split; this one is the version that goes in a paper.

The mask is not an input to anything here, and neither are FNAC, histopathology
or the conclusion field, which are the label.

A note on what the numbers can and cannot carry. Development is 26.1 per cent
malignant and test is 47.8 per cent, a shift large enough that a probability
calibrated on one will not be calibrated on the other. AUC is a ranking
statistic and is unaffected, so every comparison below is a ranking comparison;
calibration under that shift is a separate problem and is not claimed here.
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


class Base:
    """One modality: standardise on dev, fit there, score anywhere."""

    def __init__(self, C):
        self.C = C

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.clf = LogisticRegression(max_iter=2000, C=self.C).fit(
            self.sc.transform(X), y)
        return self

    def score(self, X):
        return self.clf.predict_proba(self.sc.transform(X))[:, 1]


def dev_oof(X, y, C):
    """Out-of-fold scores on development, for fitting the fusion weights."""
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    out = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups=np.arange(len(y))):
        out[te] = Base(C).fit(X[tr], y[tr]).score(X[te])
    return out


def load_split(root, split, cache, size):
    X = np.load(Path(cache) / f"none_{size}.npy")
    ids = json.loads((Path(cache) / f"none_{size}_ids.json").read_text())
    stamp = Path(cache) / "_split.json"
    if stamp.exists():
        got = json.loads(stamp.read_text())["split"]
        if got != split:
            raise SystemExit(f"{cache} holds '{got}' features, not '{split}'")
    from src import data as D
    pts = (to_patient_level(D.load_thyroidxl(root, split))
           .set_index(S.PATIENT_ID).reindex(ids).reset_index())
    assert len(pts) == len(ids) == len(X), f"{split}: cached order mismatch"
    assert pts[S.LABEL].notna().all(), f"{split}: a cached patient has no label"
    return X, pts, pts[S.LABEL].to_numpy(dtype=int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--dev-cache", default="outputs/probe/cache_train")
    ap.add_argument("--test-cache", default="outputs/probe/cache")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--c-image", type=float, default=0.1)
    ap.add_argument("--c-clin", type=float, default=1.0)
    ap.add_argument("--out", default="outputs/probe/multimodal_devtest.json")
    args = ap.parse_args()

    Xi_d, pd_, yd = load_split(args.root, "train", args.dev_cache,
                               args.image_size)
    Xi_t, pt_, yt = load_split(args.root, "test", args.test_cache,
                               args.image_size)
    print(f"  dev  {len(yd)} patients, prevalence {yd.mean():.4f}")
    print(f"  test {len(yt)} patients, prevalence {yt.mean():.4f}")
    print("  fitted on dev only; the mask is not an input\n")

    # The clinical transform is fitted on development too -- its centring and
    # medians are parameters like any other.
    clin_d, clin_t = {}, {}
    for name, fields in CONFIGS.items():
        spec = FeatureSpec.fit(pd_, fields)
        clin_d[name], clin_t[name] = spec.transform(pd_), spec.transform(pt_)

    res = {"n_dev": int(len(yd)), "n_test": int(len(yt)),
           "prevalence_dev": round(float(yd.mean()), 4),
           "prevalence_test": round(float(yt.mean()), 4),
           "protocol": "fit on development, score once on test",
           "note": "no mask in any input", "auc": {}, "delong": {}}
    scores = {}

    def record(key, s):
        scores[key] = s
        a = float(roc_auc_score(yt, s))
        res["auc"][key] = round(a, 4)
        print(f"  {key:34s} {a:.4f}")
        return a

    print("  single modality")
    record("TIRADS as recorded (no fitting)",
           pt_[S.TIRADS].to_numpy(dtype=float))
    for key, name in [("clinical: age+sex (M1)", "M1"),
                      ("clinical: TIRADS (M0)", "M0"),
                      ("clinical: age+sex+TIRADS (M2)", "M2")]:
        record(key, Base(args.c_clin).fit(clin_d[name], yd).score(clin_t[name]))
    record("image only", Base(args.c_image).fit(Xi_d, yd).score(Xi_t))

    print("\n  early fusion (concatenate)")
    for name in ("M1", "M0", "M2"):
        sc_i = StandardScaler().fit(Xi_d)
        sc_c = StandardScaler().fit(clin_d[name])
        Xd = np.hstack([sc_i.transform(Xi_d), sc_c.transform(clin_d[name])])
        Xt = np.hstack([sc_i.transform(Xi_t), sc_c.transform(clin_t[name])])
        record(f"early: image + {name}",
               Base(args.c_image).fit(Xd, yd).score(Xt))

    print("\n  late fusion (meta-model fitted on development out-of-fold)")
    oof_i = dev_oof(Xi_d, yd, args.c_image)
    base_i = Base(args.c_image).fit(Xi_d, yd)
    for name in ("M1", "M0", "M2"):
        oof_c = dev_oof(clin_d[name], yd, args.c_clin)
        meta = LogisticRegression(max_iter=2000, C=1.0).fit(
            np.column_stack([_logit(oof_i), _logit(oof_c)]), yd)
        base_c = Base(args.c_clin).fit(clin_d[name], yd)
        st = meta.predict_proba(np.column_stack([
            _logit(base_i.score(Xi_t)), _logit(base_c.score(clin_t[name]))]))[:, 1]
        record(f"late: image + {name}", st)
        res.setdefault("meta_weights", {})[name] = {
            "image": round(float(meta.coef_[0][0]), 3),
            "clinical": round(float(meta.coef_[0][1]), 3),
        }

    print("\n  DeLong, paired on the 739 test patients")
    for a, b, q in [
        ("late: image + M1", "clinical: age+sex (M1)",
         "does the image add over demographics?"),
        ("late: image + M2", "clinical: age+sex+TIRADS (M2)",
         "does the image add over all clinical data?"),
        ("late: image + M2", "TIRADS as recorded (no fitting)",
         "does it beat the grade as the clinic writes it?"),
        ("late: image + M2", "early: image + M2",
         "is late fusion worth it over concatenation?"),
    ]:
        aa, bb, z, p = delong_test(yt, scores[a], scores[b])
        res["delong"][f"{a} vs {b}"] = {
            "auc_a": round(float(aa), 4), "auc_b": round(float(bb), 4),
            "z": round(float(z), 3), "p": float(p), "question": q}
        print(f"    {q}\n      {aa:.4f} vs {bb:.4f}   z = {z:+.2f}   p = {p:.3g}")

    print("\n  95% CI, 2000-sample bootstrap")
    res["ci"] = {}
    for key in ("TIRADS as recorded (no fitting)", "image only",
                "clinical: age+sex+TIRADS (M2)", "late: image + M2"):
        point, lo, hi = bootstrap_auc_ci(yt, scores[key])[:3]
        res["ci"][key] = [round(float(point), 4), round(float(lo), 4),
                          round(float(hi), 4)]
        print(f"    {key:34s} {point:.4f}  [{lo:.4f}, {hi:.4f}]")

    rng = np.random.default_rng(1)
    perm = [roc_auc_score(rng.permutation(yt), scores["late: image + M2"])
            for _ in range(5)]
    res["label_permutation_check"] = round(float(np.mean(perm)), 4)
    print(f"\n  label-permutation check (want ~0.50)  {np.mean(perm):.4f}")

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
