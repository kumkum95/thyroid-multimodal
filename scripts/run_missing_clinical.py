"""Multimodal classification when the clinical record is incomplete.

    python scripts/run_missing_clinical.py

A fusion model is nearly always evaluated where every clinical field is
present. The field carrying almost all of the clinical signal in this cohort
-- the radiologist's TI-RADS category -- is also the field most often absent
wherever automated support is actually wanted, because recording it requires
the reader whose absence motivates the model. This script measures what each
fusion scheme does as that one field disappears.

Everything is fitted on the 3354 development patients. The held-out 739 are
scored once per availability level, with TI-RADS hidden for a random subset of
patients, repeated over independent draws. Every arm sees the same draw, so the
comparison at each level is paired. Age and sex are never hidden: they are
recorded for 98.7 and 100 per cent of patients and do not depend on anyone
having read the images.

The image branch is a frozen ImageNet encoder, so every image-dependent arm
here is a floor rather than a ceiling. All arms share that same branch, which
is what makes the comparison between them meaningful.

Arms:
  clinical only        age, sex, TI-RADS; missing grades mean-imputed
  image only           no clinical input at all, so flat across availability
  early, imputed       one model over image features and clinical columns
  early, indicator     the same plus a column recording whether the grade was
                       observed, and its interaction with the grade
  late, imputed        each modality reduced to a score, then a fusion head
  early, aware         concatenation with the clinical block separately scaled
                       and the fit exposed to missing grades
  late, aware          three branches -- image, the always-recorded fields, and
                       the grade alone -- with a head told whether the grade
                       arrived, fitted across dropout rates

Two mechanisms are under test, and both are fitted on development only:

  1. A scale on the clinical block, chosen by cross-validation inside
     development. Concatenation puts 1280 image dimensions and a dozen clinical
     ones under one shared L2 penalty, a 100:1 imbalance that buries the
     clinical block; scaling a standardised block by g is equivalent to
     dividing its penalty by g squared.
  2. Training rows replicated with TI-RADS dropped at several rates, so the fit
     meets both regimes rather than only the complete one.

Applied to concatenation (early, aware) they do not recover what concatenation
loses, and that arm trails. Applied to a stacked head over a separated grade
branch (late, aware) they leave the ranking where plain stacking already had it
-- the gain is at most 0.0066 AUC -- while cutting the calibration error nearly
in half once the grade is gone. That split between ranking and probability is
the result this script exists to measure, so both are recorded at every level.

No quantity here is chosen by looking at the held-out split.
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

FOLDS = 5
SEED = 0

# Availability of TI-RADS at deployment: 1.0 is the complete record every
# published fusion number is reported on, 0.0 the setting with no reader.
LEVELS = (1.0, 0.75, 0.5, 0.25, 0.0)

# Rates the availability-aware fit is exposed to during training. It never
# sees the test draws, only these.
TRAIN_DROP = (0.0, 0.25, 0.5, 0.75, 1.0)

# Capped at 32 deliberately. A scale of g divides the clinical block's penalty
# by g squared, so beyond this the block is effectively unregularised: the fit
# becomes ill-conditioned and lbfgs stops converging in reasonable time, which
# is a property of the problem rather than a budget we should spend. The dev
# table printed below shows the selection is well inside this range.
GAMMA_GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)

# Folds used only to choose the clinical block scale. Fewer than the five used
# elsewhere, because this is a one-dimensional selection over a coarse grid and
# the chosen value is reported with its whole table for inspection.
GAMMA_FOLDS = 3

# Reference values from run_multimodal_devtest.py, which this script must
# reproduce at full availability. A drift here means something changed
# underneath and the curve below is not comparable to the complete-record
# numbers it is meant to extend.
REFERENCE = {
    "clinical only": 0.9404,
    "image only": 0.8325,
    "early, imputed": 0.9066,
    "late, imputed": 0.9497,
}
TOLERANCE = 0.0025


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error, equal-width bins, weighted by occupancy."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


class Base:
    """One modality: standardise on development, fit there, score anywhere."""

    def __init__(self, C: float):
        self.C = C

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.clf = LogisticRegression(max_iter=2000, C=self.C).fit(
            self.sc.transform(X), y)
        return self

    def score(self, X):
        return self.clf.predict_proba(self.sc.transform(X))[:, 1]


def dev_oof(X, y, C):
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


def draw_observed(n: int, availability: float, rng: np.random.Generator):
    """Exactly round(availability*n) patients keep their grade.

    An exact count rather than independent coin flips, so that the level on
    the x-axis is the level actually applied and does not itself carry
    sampling noise.
    """
    k = int(round(availability * n))
    obs = np.zeros(n, dtype=bool)
    obs[rng.permutation(n)[:k]] = True
    return obs


def clinical_block(spec: FeatureSpec, pts, observed: np.ndarray,
                   *, aware: bool) -> np.ndarray:
    """Clinical columns with the grade hidden where `observed` is False.

    Hiding is done by setting the field to NaN and letting the development
    -fitted transform impute it, which is exactly what a deployed model with a
    mean-imputation policy would do. `aware` appends the observation indicator
    and its interaction with the imputed grade, so a model can learn to
    discount a grade it knows it did not receive.
    """
    masked = pts.copy()
    masked.loc[~observed, S.TIRADS] = np.nan
    X = spec.transform(masked)
    if not aware:
        return X
    ind = observed.astype(float)[:, None]
    n_grade = S.TIRADS_MAX - S.TIRADS_MIN            # thermometer width
    grade = X[:, -n_grade:]
    return np.hstack([X, ind, grade * ind])


class EarlyFusion:
    """One model over both modalities, with a scaled clinical block.

    Both blocks are standardised on development. The clinical block is then
    multiplied by `gamma`, which under a shared L2 penalty is equivalent to
    giving that block a penalty smaller by gamma squared -- the correction
    plain concatenation lacks.
    """

    def __init__(self, C: float, gamma: float = 1.0, aware: bool = False):
        self.C, self.gamma, self.aware = C, gamma, aware

    def fit(self, Xi, Xc, y):
        self.sc_i = StandardScaler().fit(Xi)
        self.sc_c = StandardScaler().fit(Xc)
        self.clf = LogisticRegression(max_iter=4000, C=self.C).fit(
            self._stack(Xi, Xc), y)
        return self

    def _stack(self, Xi, Xc):
        return np.hstack([self.sc_i.transform(Xi),
                          self.sc_c.transform(Xc) * self.gamma])

    def score(self, Xi, Xc):
        return self.clf.predict_proba(self._stack(Xi, Xc))[:, 1]


def augment(Xi, pts, y, spec, rates, seed, *, aware=True):
    """Replicate the rows once per dropout rate, hiding grades at that rate."""
    rng = np.random.default_rng(seed)
    Xi_parts, Xc_parts, y_parts = [], [], []
    for rate in rates:
        obs = draw_observed(len(y), 1.0 - rate, rng)
        Xi_parts.append(Xi)
        Xc_parts.append(clinical_block(spec, pts, obs, aware=aware))
        y_parts.append(y)
    return (np.vstack(Xi_parts), np.vstack(Xc_parts),
            np.concatenate(y_parts))


def pick_gamma(Xi, pts, y, spec, C, rates, seed):
    """Choose the clinical block scale by grouped CV inside development.

    Scored as the mean AUC over the same dropout rates the fit is exposed to,
    so the chosen scale is the one that serves the whole availability range
    rather than the complete-record end of it.
    """
    cv = StratifiedGroupKFold(n_splits=GAMMA_FOLDS, shuffle=True,
                              random_state=seed)
    folds = list(cv.split(Xi, y, groups=np.arange(len(y))))
    table = {}
    for gamma in GAMMA_GRID:
        print(f"    gamma {gamma:5g} ...", end="", flush=True)
        per_rate = {r: [] for r in rates}
        for tr, te in folds:
            Xi_a, Xc_a, y_a = augment(Xi[tr], pts.iloc[tr].reset_index(drop=True),
                                      y[tr], spec, rates, seed)
            model = EarlyFusion(C, gamma, aware=True).fit(Xi_a, Xc_a, y_a)
            rng = np.random.default_rng(seed + 1000)
            pts_te = pts.iloc[te].reset_index(drop=True)
            for r in rates:
                obs = draw_observed(len(te), 1.0 - r, rng)
                Xc_te = clinical_block(spec, pts_te, obs, aware=True)
                s = model.score(Xi[te], Xc_te)
                if len(np.unique(y[te])) > 1:
                    per_rate[r].append(roc_auc_score(y[te], s))
        table[gamma] = float(np.mean([np.mean(v) for v in per_rate.values()]))
        print(f" dev CV {table[gamma]:.4f}", flush=True)
    best = max(table, key=table.get)
    return best, {str(k): round(v, 4) for k, v in table.items()}


def oof_under_mask(X_full, pts, y, spec, C, rates, seed, *, fields_mask):
    """Development out-of-fold scores for a branch, once per dropout rate.

    The branch is fitted on each fold's training patients with the record
    complete, then scored on the held-out patients with the grade hidden at
    each rate. That is the deployment asymmetry: the model was trained where
    the field existed and meets patients where it does not.
    """
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    out = {r: np.zeros(len(y)) for r in rates}
    obs_out = {r: np.zeros(len(y), dtype=bool) for r in rates}
    rng = np.random.default_rng(seed)
    for tr, te in cv.split(X_full, y, groups=np.arange(len(y))):
        model = Base(C).fit(X_full[tr], y[tr])
        pts_te = pts.iloc[te].reset_index(drop=True)
        for r in rates:
            obs = (np.ones(len(te), bool) if not fields_mask
                   else draw_observed(len(te), 1.0 - r, rng))
            Xte = clinical_block(spec, pts_te, obs, aware=False)
            out[r][te] = model.score(Xte)
            obs_out[r][te] = obs
    return out, obs_out


class LateAware:
    """Late fusion that is told whether the grade arrived.

    Three branches rather than two: the image, the exogenous fields that are
    always recorded, and the grade on its own. Splitting the clinical side is
    what leaves the head something to lean on when the grade is gone, and the
    observation indicator with its interaction lets the head discount a grade
    it knows was imputed. The head is fitted on development out-of-fold scores
    replicated across dropout rates, so it sees every regime.
    """

    def __init__(self, C_image: float, C_clin: float):
        self.C_image, self.C_clin = C_image, C_clin

    def fit(self, Xi, pts, y, spec_endo, spec_exo, rates, seed):
        self.spec_endo, self.spec_exo = spec_endo, spec_exo
        Xendo = clinical_block(spec_endo, pts, np.ones(len(y), bool),
                               aware=False)
        Xexo = spec_exo.transform(pts)

        oof_i = dev_oof(Xi, y, self.C_image)
        oof_e = dev_oof(Xexo, y, self.C_clin)
        oof_g, obs_g = oof_under_mask(Xendo, pts, y, spec_endo, self.C_clin,
                                      rates, seed, fields_mask=True)

        rows, labels = [], []
        for r in rates:
            rows.append(self._meta(oof_i, oof_e, oof_g[r], obs_g[r]))
            labels.append(y)
        self.head = LogisticRegression(max_iter=4000, C=1.0).fit(
            np.vstack(rows), np.concatenate(labels))

        self.b_i = Base(self.C_image).fit(Xi, y)
        self.b_e = Base(self.C_clin).fit(Xexo, y)
        self.b_g = Base(self.C_clin).fit(Xendo, y)
        return self

    @staticmethod
    def _meta(si, se, sg, obs):
        li, le, lg = _logit(si), _logit(se), _logit(sg)
        o = obs.astype(float)
        return np.column_stack([li, le, lg, o, lg * o])

    def score(self, Xi, pts, observed):
        Xendo = clinical_block(self.spec_endo, pts, observed, aware=False)
        Xexo = self.spec_exo.transform(pts)
        m = self._meta(self.b_i.score(Xi), self.b_e.score(Xexo),
                       self.b_g.score(Xendo), observed)
        return self.head.predict_proba(m)[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--dev-cache", default="outputs/probe/cache_train")
    ap.add_argument("--test-cache", default="outputs/probe/cache")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--c-image", type=float, default=0.1)
    ap.add_argument("--c-clin", type=float, default=1.0)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--gamma", type=float, default=None,
                    help="skip the development search and use this clinical "
                         "block scale; for re-running the curve only")
    ap.add_argument("--out", default="outputs/probe/missing_clinical.json")
    args = ap.parse_args()

    Xi_d, pd_, yd = load_split(args.root, "train", args.dev_cache,
                               args.image_size)
    Xi_t, pt_, yt = load_split(args.root, "test", args.test_cache,
                               args.image_size)
    print(f"  dev  {len(yd)} patients, prevalence {yd.mean():.4f}")
    print(f"  test {len(yt)} patients, prevalence {yt.mean():.4f}")
    print(f"  {args.draws} draws per availability level, paired across arms")
    print("  no mask, no FNAC, no histopathology in any input\n")

    spec_full = FeatureSpec.fit(pd_, CONFIGS["M2"])
    spec_exo = FeatureSpec.fit(pd_, CONFIGS["M1"])
    Xc_d_plain = clinical_block(spec_full, pd_, np.ones(len(yd), bool),
                               aware=False)
    Xc_d_aware = clinical_block(spec_full, pd_, np.ones(len(yd), bool),
                               aware=True)
    Xe_d = spec_exo.transform(pd_)

    # --- arms fitted once on development -----------------------------------
    print("  fitting on development")
    m_clin = Base(args.c_clin).fit(Xc_d_plain, yd)
    m_img = Base(args.c_image).fit(Xi_d, yd)
    m_early = EarlyFusion(args.c_image, 1.0).fit(Xi_d, Xc_d_plain, yd)
    m_early_ind = EarlyFusion(args.c_image, 1.0, aware=True).fit(
        Xi_d, Xc_d_aware, yd)

    # Late fusion: each modality to a score, then a head on development
    # out-of-fold predictions. The exogenous branch is kept separate so the
    # head still has something when the grade is gone.
    oof_i = dev_oof(Xi_d, yd, args.c_image)
    oof_c = dev_oof(Xc_d_plain, yd, args.c_clin)
    head = LogisticRegression(max_iter=2000, C=1.0).fit(
        np.column_stack([_logit(oof_i), _logit(oof_c)]), yd)

    if args.gamma is None:
        gamma, gamma_table = pick_gamma(Xi_d, pd_, yd, spec_full, args.c_image,
                                        TRAIN_DROP, SEED)
        print(f"  clinical block scale chosen on development: gamma = {gamma:g}")
    else:
        gamma, gamma_table = args.gamma, "not searched: --gamma was given"
        print(f"  clinical block scale supplied: gamma = {gamma:g}")
    Xi_a, Xc_a, y_a = augment(Xi_d, pd_, yd, spec_full, TRAIN_DROP, SEED)
    m_aware = EarlyFusion(args.c_image, gamma, aware=True).fit(Xi_a, Xc_a, y_a)
    print(f"    fitted on {len(y_a)} augmented development rows\n")

    spec_endo = FeatureSpec.fit(pd_, CONFIGS["M0"])
    m_late_aware = LateAware(args.c_image, args.c_clin).fit(
        Xi_d, pd_, yd, spec_endo, spec_exo, TRAIN_DROP, SEED)
    print("  availability-aware late fusion fitted: head weights "
          + ", ".join(f"{n}={w:+.3f}" for n, w in zip(
              ("image", "exo", "grade", "observed", "grade x observed"),
              m_late_aware.head.coef_[0])) + "\n")

    img_test = m_img.score(Xi_t)

    def arms(obs):
        Xc_p = clinical_block(spec_full, pt_, obs, aware=False)
        Xc_a_t = clinical_block(spec_full, pt_, obs, aware=True)
        late = head.predict_proba(np.column_stack([
            _logit(img_test), _logit(m_clin.score(Xc_p))]))[:, 1]
        return {
            "clinical only": m_clin.score(Xc_p),
            "image only": img_test,
            "early, imputed": m_early.score(Xi_t, Xc_p),
            "early, indicator": m_early_ind.score(Xi_t, Xc_a_t),
            "late, imputed": late,
            "early, aware": m_aware.score(Xi_t, Xc_a_t),
            "late, aware": m_late_aware.score(Xi_t, pt_, obs),
        }

    names = list(arms(np.ones(len(yt), bool)))
    curve = {n: {} for n in names}
    for level in LEVELS:
        per_arm = {n: {"auc": [], "ece": [], "brier": []} for n in names}
        rng = np.random.default_rng(SEED)
        for d in range(args.draws):
            obs = draw_observed(len(yt), level, rng)
            for n, s in arms(obs).items():
                per_arm[n]["auc"].append(roc_auc_score(yt, s))
                per_arm[n]["ece"].append(ece(yt, s))
                per_arm[n]["brier"].append(brier(yt, s))
        print(f"  TI-RADS available for {level:4.0%} of patients"
              f"{'':12s}AUC          ECE     Brier")
        for n in names:
            v = np.asarray(per_arm[n]["auc"])
            e = np.asarray(per_arm[n]["ece"])
            b = np.asarray(per_arm[n]["brier"])
            sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            curve[n][f"{level:.2f}"] = {
                "mean": round(float(v.mean()), 4), "sd": round(sd, 4),
                "min": round(float(v.min()), 4),
                "max": round(float(v.max()), 4),
                "ece": round(float(e.mean()), 4),
                "brier": round(float(b.mean()), 4),
            }
            print(f"      {n:22s} {v.mean():.4f} +/- {sd:.4f}   "
                  f"{e.mean():.4f}  {b.mean():.4f}")
        print()

    # --- the guard: full availability must reproduce the known numbers -----
    drift = {}
    for n, want in REFERENCE.items():
        got = curve[n]["1.00"]["mean"]
        if abs(got - want) > TOLERANCE:
            drift[n] = {"expected": want, "got": got}
    if drift:
        print("  WARNING: full-availability numbers do not match "
              "run_multimodal_devtest.py")
        for n, d in drift.items():
            print(f"    {n}: expected {d['expected']:.4f}, got {d['got']:.4f}")
    else:
        print("  full availability reproduces run_multimodal_devtest.py "
              f"within {TOLERANCE}")

    out = {
        "cohort": "thyroidxl",
        "protocol": "fit on development, score the held-out split once per "
                    "draw; TI-RADS hidden for a random subset of patients",
        "n_dev": int(len(yd)), "n_test": int(len(yt)),
        "prevalence_dev": round(float(yd.mean()), 4),
        "prevalence_test": round(float(yt.mean()), 4),
        "image_branch": "frozen ImageNet efficientnet_b0, a floor",
        "draws_per_level": args.draws,
        "levels": list(LEVELS),
        "train_drop_rates": list(TRAIN_DROP),
        "gamma_chosen_on_dev": gamma,
        "gamma_dev_cv": gamma_table,
        "augmented_dev_rows": int(len(y_a)),
        "reference_check": drift or "matches run_multimodal_devtest.py",
        "curve": curve,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"\n  wrote {p}")


if __name__ == "__main__":
    main()
