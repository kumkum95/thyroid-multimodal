"""Does AWARE's mechanism reappear on a cohort it was not built on?

    python scripts/run_stanford_replication.py \
        --token-file "C:/Users/Prachee Kashnyal/redivis_token.txt"

This is a mechanism check, not a performance comparison, and the distinction is
forced on us by the cohort. Stanford Cine-clip has 192 nodules of which 17 are
malignant. A difference in AUC between two fusion arms on 17 positives has a
confidence interval wide enough to contain almost anything, and we report the
interval so that nobody reads the point estimate as a result.

What 17 positives can support is a question about sign. On ThyroidXL the head
learned, without being told, to weight the TI-RADS channel far less when the
grade was imputed than when it was observed. If that is a property of the
fusion design rather than of one cohort, the same ordering should appear here.
If it does not, the finding was about ThyroidXL.

Two differences from the ThyroidXL protocol are unavoidable and both are
recorded in the output. There is no development split to fit on, so everything
is cross-validated: base models, head and feature scaling are fitted inside
each training fold and the held-out fold is scored with the grade hidden.
And Stanford records all five TI-RADS subcomponents, where ThyroidXL records
only the level; we use the level alone, because a richer endogenous block here
than there would make the two results incomparable.

Prevalence differs sharply -- 8.9 per cent here against 47.8 per cent in the
ThyroidXL held-out split -- so absolute calibration numbers are not comparable
across cohorts either. The comparison that survives is between arms, within
this cohort, on the same folds and the same draws.

No mask is used; see scripts/embed_stanford.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.schema as S  # noqa: E402

LEVELS = (1.0, 0.75, 0.5, 0.25, 0.0)
TRAIN_DROP = (0.0, 0.25, 0.5, 0.75, 1.0)
DRAWS = 20
FOLDS = 5
INNER_FOLDS = 3
SEED = 0
BOOTSTRAP = 2000


# ---------------------------------------------------------------- the cohort

def load_token(token_file: str | None) -> None:
    if os.environ.get("REDIVIS_API_TOKEN"):
        return
    if not token_file:
        raise SystemExit("pass --token-file, or set REDIVIS_API_TOKEN")
    p = Path(token_file)
    if not p.exists():
        raise SystemExit(f"token file {p} not found")
    tok = p.read_text(encoding="utf-8-sig").strip()
    if "=" in tok.splitlines()[0]:
        tok = tok.splitlines()[0].split("=", 1)[1].strip().strip("\"'")
    os.environ["REDIVIS_API_TOKEN"] = tok


def load_metadata(cache: Path, token_file: str | None) -> pd.DataFrame:
    """The 192-row clinical table, cached locally after the first fetch.

    Cached because it is small, because the replication should not need the
    network to rerun, and because data/ is not tracked by git -- this is
    per-patient clinical data and the repository is public.
    """
    if cache.exists():
        df = pd.read_csv(cache)
        print(f"  clinical table from {cache} ({len(df)} rows)")
    else:
        load_token(token_file)
        import redivis
        t = (redivis.organization("aimi")
             .dataset("thyroid_ultrasound_cine_clip:2n5z", version="1.0")
             .table("metadata"))
        df = pd.DataFrame(t.to_arrow_table().to_pylist())
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
        print(f"  clinical table fetched and cached to {cache} "
              f"({len(df)} rows)")
    return df


def to_schema(meta: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Stanford's columns under this project's names, in feature order.

    histopath_diagnosis is the label and never becomes a feature. The TI-RADS
    subcomponents are deliberately dropped: ThyroidXL has only the level, and
    the external check has to ask the same question of the same inputs.
    """
    need = {"annot_id", "age", "sex", "ti_rads_level", "histopath_diagnosis"}
    missing = need - set(meta.columns)
    if missing:
        raise SystemExit(f"clinical table lacks {sorted(missing)}")
    df = meta.set_index("annot_id").reindex(ids)
    if df["histopath_diagnosis"].isna().any():
        raise SystemExit("a nodule in the feature cache has no label")
    out = pd.DataFrame({
        S.PATIENT_ID: ids,
        S.AGE: pd.to_numeric(df["age"], errors="coerce").to_numpy(),
        S.SEX: df["sex"].map({"Female": 1, "Male": 0}).to_numpy(),
        S.TIRADS: pd.to_numeric(df["ti_rads_level"],
                                errors="coerce").to_numpy(),
        S.LABEL: pd.to_numeric(df["histopath_diagnosis"],
                               errors="coerce").astype(int).to_numpy(),
    })
    if out[S.SEX].isna().any():
        raise SystemExit("an unmapped sex value; expected Female or Male")
    return out


# ------------------------------------------------------------------- pieces

def ece(y, p, bins=10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def draw_observed(n, availability, rng):
    k = int(round(availability * n))
    obs = np.zeros(n, dtype=bool)
    obs[rng.permutation(n)[:k]] = True
    return obs


class Base:
    """Standardise, then a logistic regression. Fitted inside a fold only."""

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        self.clf = LogisticRegression(max_iter=4000, C=self.C).fit(
            self.sc.transform(X), y)
        return self

    def score(self, X):
        return self.clf.predict_proba(self.sc.transform(X))[:, 1]


def thermometer(tirads, fill):
    """The ThyroidXL endogenous block: tirads_ge_2 .. tirads_ge_5."""
    t = pd.to_numeric(pd.Series(tirads), errors="coerce").fillna(fill)
    return np.column_stack([(t >= k).to_numpy(dtype=float)
                            for k in range(2, S.TIRADS_MAX + 1)])


def exo_block(pts, age_mean, age_std, sex_fill):
    age = pd.to_numeric(pts[S.AGE], errors="coerce").fillna(age_mean)
    z = ((age - age_mean) / age_std).to_numpy(dtype=float)
    sex = pd.to_numeric(pts[S.SEX], errors="coerce").fillna(sex_fill)
    return np.column_stack([z, z ** 2, sex.to_numpy(dtype=float)])


def meta_row(si, se, sg, obs):
    li, le, lg = _logit(si), _logit(se), _logit(sg)
    o = obs.astype(float)
    return np.column_stack([li, le, lg, o, lg * o])


# ---------------------------------------------------------------- the arms

def fit_fold(Xi, pts, y, rng, aware: bool):
    """Fit the three base models and the head on one training fold."""
    age = pd.to_numeric(pts[S.AGE], errors="coerce")
    stats = (float(age.mean()), float(age.std() or 1.0),
             float(pd.to_numeric(pts[S.SEX], errors="coerce").median()))
    fill = float(pd.to_numeric(pts[S.TIRADS], errors="coerce").median())

    Xe = exo_block(pts, *stats)
    Xg = thermometer(pts[S.TIRADS], fill)

    b_i = Base().fit(Xi, y)
    b_e = Base().fit(Xe, y)
    b_g = Base().fit(Xg, y)

    # The head's rows must not contain a base model's prediction on a patient
    # that model was fitted on, or the grade channel arrives at the head
    # sharper than it will ever be at test time and the coefficient the whole
    # experiment is about is biased. On ThyroidXL that is five-fold
    # out-of-fold; here a training fold holds about thirteen positives, so an
    # inner three-fold still leaves four or five positives per inner fold and
    # the same construction is available.
    inner = list(StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True,
                                 random_state=SEED).split(Xi, y))
    si, se = np.zeros(len(y)), np.zeros(len(y))
    for itr, ite in inner:
        si[ite] = Base().fit(Xi[itr], y[itr]).score(Xi[ite])
        se[ite] = Base().fit(Xe[itr], y[itr]).score(Xe[ite])

    rows, labels = [], []
    for rate in TRAIN_DROP:
        obs = rng.random(len(y)) >= rate
        tg = pts[S.TIRADS].to_numpy(dtype=float).copy()
        tg[~obs] = np.nan
        Xg_masked = thermometer(tg, fill)
        sg = np.zeros(len(y))
        for itr, ite in inner:
            # fitted on complete records, scored with the grade as it arrives
            sg[ite] = Base().fit(Xg[itr], y[itr]).score(Xg_masked[ite])
        rows.append(meta_row(si, se, sg, obs) if aware
                    else meta_row(si, se, sg, np.ones(len(y), bool))[:, :3])
        labels.append(y)
    head = LogisticRegression(max_iter=4000, C=1.0).fit(
        np.vstack(rows), np.concatenate(labels))
    return dict(b_i=b_i, b_e=b_e, b_g=b_g, head=head, stats=stats, fill=fill)


def score_fold(m, Xi, pts, observed, aware: bool):
    Xe = exo_block(pts, *m["stats"])
    tg = pts[S.TIRADS].to_numpy(dtype=float).copy()
    tg[~observed] = np.nan
    sg = m["b_g"].score(thermometer(tg, m["fill"]))
    z = meta_row(m["b_i"].score(Xi), m["b_e"].score(Xe), sg, observed)
    return m["head"].predict_proba(z if aware else z[:, :3])[:, 1]


def boot_ci(y, p, reps, rng):
    """Percentile bootstrap for an AUC on very few positives."""
    out = []
    n = len(y)
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(roc_auc_score(y[idx], p[idx]))
    if not out:
        return (float("nan"), float("nan"))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features",
                    default="outputs/probe/cache_stanford/all_256.npy")
    ap.add_argument("--token-file")
    ap.add_argument("--metadata-cache", default="data/stanford/metadata.csv")
    ap.add_argument("--out", default="outputs/probe/stanford_replication.json")
    ap.add_argument("--draws", type=int, default=DRAWS,
                    help="masking draws per level; lower only for a smoke run")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    args = ap.parse_args()

    feat = Path(args.features)
    if not feat.exists():
        print(f"  {feat} not found -- run scripts/embed_stanford.py first")
        return 1
    Xi = np.load(feat)
    ids = json.loads(feat.with_name(feat.stem + "_ids.json")
                     .read_text(encoding="utf-8"))
    meta_file = feat.with_name(feat.stem + "_meta.json")
    emb_meta = json.loads(meta_file.read_text(encoding="utf-8")) \
        if meta_file.exists() else {}
    if emb_meta.get("mask_used", False):
        raise SystemExit("these features were built with the mask; refusing")

    pts = to_schema(load_metadata(Path(args.metadata_cache), args.token_file),
                    ids)
    y = pts[S.LABEL].to_numpy(dtype=int)
    print(f"  {len(y)} nodules, {int(y.sum())} malignant "
          f"({100 * y.mean():.1f}%), image features {Xi.shape}")
    print(f"  frames: {emb_meta.get('frames_per_nodule', 'unknown')}, "
          f"mask used: {emb_meta.get('mask_used', 'unknown')}\n")

    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(Xi, y))
    print("  positives per held-out fold: "
          + ", ".join(str(int(y[te].sum())) for _, te in folds))

    arms = {"late, imputed": False, "AWARE": True}
    curve: dict[str, dict] = {arm: {} for arm in arms}
    weights = []

    for arm, aware in arms.items():
        for level in LEVELS:
            aucs, eces, briers = [], [], []
            for d in range(args.draws):
                oof = np.zeros(len(y))
                for f, (tr, te) in enumerate(folds):
                    rng = np.random.default_rng(
                        (SEED * 131 + f) * 977 + d)
                    m = fit_fold(Xi[tr], pts.iloc[tr].reset_index(drop=True),
                                 y[tr], rng, aware)
                    if aware and level == LEVELS[0] and d == 0:
                        weights.append(m["head"].coef_[0].tolist())
                    obs = draw_observed(len(te), level,
                                        np.random.default_rng(
                                            9000 + d * 17 + f))
                    oof[te] = score_fold(
                        m, Xi[te], pts.iloc[te].reset_index(drop=True),
                        obs, aware)
                aucs.append(roc_auc_score(y, oof))
                eces.append(ece(y, oof))
                briers.append(brier_score_loss(y, oof))
                if d == 0:
                    lo, hi = boot_ci(y, oof, args.bootstrap,
                                     np.random.default_rng(7))
            curve[arm][f"{level:.2f}"] = {
                "auc": round(float(np.mean(aucs)), 4),
                "auc_sd": round(float(np.std(aucs)), 4),
                "auc_ci95_first_draw": [round(lo, 4), round(hi, 4)],
                "ece": round(float(np.mean(eces)), 4),
                "brier": round(float(np.mean(briers)), 4),
            }
            r = curve[arm][f"{level:.2f}"]
            print(f"    {arm:14s} {level:4.0%}  AUC {r['auc']:.4f} "
                  f"[{r['auc_ci95_first_draw'][0]:.3f}, "
                  f"{r['auc_ci95_first_draw'][1]:.3f}]   "
                  f"ECE {r['ece']:.4f}   Brier {r['brier']:.4f}")

    W = np.array(weights)
    names = ["image", "exo", "grade", "observed", "grade x observed"]
    print("\n  AWARE head weights, mean over the five folds")
    for n, mu, sd in zip(names, W.mean(axis=0), W.std(axis=0)):
        print(f"    {n:18s} {mu:+.3f} +/- {sd:.3f}")
    w_obs = W[:, 2] + W[:, 4]
    w_imp = W[:, 2]
    print(f"\n  grade weight observed {w_obs.mean():+.3f}, "
          f"imputed {w_imp.mean():+.3f}")
    print(f"  the discount reproduces in {int((w_obs > w_imp).sum())} "
          f"of {len(W)} folds")

    payload = {
        "cohort": "stanford thyroid ultrasound cine-clip, v1.0",
        "question": "does the learned discount reappear outside ThyroidXL?",
        "n": int(len(y)),
        "n_malignant": int(y.sum()),
        "prevalence": round(float(y.mean()), 4),
        "protocol": f"{FOLDS}-fold outer cross-validation with {INNER_FOLDS}-fold "
                    f"inner out-of-fold scores feeding the head, {args.draws} "
                    f"masking draws per level; no development split exists in "
                    f"this cohort",
        "endogenous_block": "ti_rads_level only; the five subcomponents this "
                            "release also records are deliberately unused, so "
                            "the inputs match the ThyroidXL experiment",
        "image_branch": emb_meta.get("backbone", "unknown"),
        "mask_used": emb_meta.get("mask_used"),
        "positives_per_fold": [int(y[te].sum()) for _, te in folds],
        "curve": curve,
        "head_weights_per_fold": {
            n: [round(v, 4) for v in W[:, i]] for i, n in enumerate(names)},
        "grade_weight_observed_mean": round(float(w_obs.mean()), 4),
        "grade_weight_imputed_mean": round(float(w_imp.mean()), 4),
        "discount_reproduced_in_folds": int((w_obs > w_imp).sum()),
        "caveat": "17 positives; the AUC interval is wide enough that the "
                  "point estimates should not be read as a comparison. The "
                  "sign of the discount is what this cohort can speak to.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\n  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
