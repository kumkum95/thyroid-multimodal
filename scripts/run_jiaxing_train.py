"""Train M3 on Jiaxing itself, grouped 5-fold, to isolate why transfer failed.

    python scripts/run_jiaxing_train.py --data /kaggle/input/jiaxing-thyroid

M3 trained on ThyroidXL scores 0.5483 on Jiaxing against 0.9464 at home, and
the reload path is known-good (it reproduces ThyroidXL's own per-seed AUCs).
The dataset's own authors report 0.708-0.790 for their model and 0.647-0.805
for plain Maxpool and Meanpool MIL, so the signal is there. That leaves one
ambiguity the transfer number cannot settle:

    (a) our architecture is fine and simply does not transport
    (b) our architecture is weaker than theirs on this kind of data

Training the same M3 on this cohort separates them. Reaching roughly 0.75
in-domain means (a): the architecture works here, and the failure is transport.
Landing near 0.55 again means (b), and the comparison to their numbers becomes
a statement about our model rather than about domain shift.

Protocol notes that keep this honest:

* Folds are patient-level StratifiedGroupKFold, and the validation split inside
  each fold is carved patient-level too, so no patient's images straddle a
  boundary. With a median of 9 images per patient an image-level split would
  leak heavily and inflate the result into exactly the range we are testing for.
* The temperature and the operating threshold are fitted on each fold's own
  validation split, never on its test fold.
* Predictions are pooled out-of-fold, so the headline AUC is computed once over
  all 842 patients rather than averaged across folds. That is directly
  comparable to the 0.5483 transfer number, which was also one AUC over 842.
* --max-images must cover the largest bag here (31). It is not a free knob on
  this cohort: see the bag-size section in src/jiaxing.py. The first run of
  this script used the project default of 6, discarded 43% of the images, and
  returned 0.5345 -- a number that answers neither (a) nor (b).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import metrics as M
from src import schema as S
from src.jiaxing import coverage, load_cohort, missing_images
from src.train import TrainConfig, evaluate_cohort, train_model

# For the side-by-side in the output.
REFERENCE = {
    "m3_transfer_from_thyroidxl": 0.5483,
    "frozen_imagenet_probe": 0.5622,
    "paper_thyus2path": [0.708, 0.790],
    "paper_maxpool": [0.652, 0.805],
    "paper_meanpool": [0.647, 0.737],
    "m3_in_domain_thyroidxl": 0.9464,
}


def patient_table(df):
    """One row per patient: id and label, in a stable order."""
    pts = df.groupby(S.PATIENT_ID)[S.LABEL].first().reset_index()
    return pts[S.PATIENT_ID].to_numpy(), pts[S.LABEL].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/jiaxing_raw")
    ap.add_argument("--out", default="outputs/jiaxing_train")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--max-images", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0,
                    help="patients to keep, smoke test only")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_cohort(args.data)
    cov = coverage(df)
    print("Jiaxing cohort")
    for k, v in cov.items():
        print(f"  {k}: {v}")

    absent = missing_images(df)
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} images named by the loader are not on disk, e.g. "
            f"{absent[:3]}. Training over placeholders would produce a "
            "plausible-looking AUC computed on noise."
        )

    if args.limit:
        ids, y = patient_table(df)
        pos = ids[y == 1][: args.limit // 2]
        neg = ids[y == 0][: args.limit - args.limit // 2]
        df = df[df[S.PATIENT_ID].isin(set(pos) | set(neg))].copy()
        print(f"  LIMITED to {df[S.PATIENT_ID].nunique()} patients (smoke test)")

    if not torch.cuda.is_available():
        print("  WARNING: no GPU visible; this will be impractically slow.")

    ids, y = patient_table(df)
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True,
                              random_state=args.seed)

    oof = np.full(len(ids), np.nan, dtype=float)
    index_of = {pid: i for i, pid in enumerate(ids)}
    folds = []

    for fold, (tr_idx, te_idx) in enumerate(
        cv.split(ids, y, groups=np.arange(len(ids)))
    ):
        # Carve validation out of the training patients only, stratified, so
        # model selection and calibration never see the test fold.
        tr_ids, val_ids = train_test_split(
            ids[tr_idx], test_size=args.val_frac,
            stratify=y[tr_idx], random_state=args.seed,
        )
        test_ids = ids[te_idx]

        train_df = df[df[S.PATIENT_ID].isin(set(tr_ids))].copy()
        val_df = df[df[S.PATIENT_ID].isin(set(val_ids))].copy()
        test_df = df[df[S.PATIENT_ID].isin(set(test_ids))].copy()

        for frame, name in ((val_df, "val"), (test_df, "test")):
            present = set(frame[S.LABEL].unique())
            if present != {0, 1}:
                raise SystemExit(
                    f"fold {fold} {name} split has only class(es) "
                    f"{sorted(present)}; calibration and the threshold need both."
                )

        print(f"\n--- fold {fold}: train {len(tr_ids)} / val {len(val_ids)} "
              f"/ test {len(test_ids)} patients ---", flush=True)

        cfg = TrainConfig(
            config="M3",
            backbone=args.backbone,
            image_size=args.image_size,
            max_images=args.max_images,
            batch_size=args.batch_size,
            epochs=args.epochs,
            num_workers=args.num_workers,
            seed=args.seed,
        )
        fitted = train_model(train_df, val_df, cfg,
                             out_dir / f"fold{fold}", resume=False)
        scored = evaluate_cohort(fitted, test_df, cfg, f"jiaxing_fold{fold}")
        scores = scored.pop("_scores", None)

        if scores is not None:
            for pid, p in zip(scores["patient_id"], scores["prob"]):
                oof[index_of[pid]] = p

        folds.append({"fold": fold, "n_test": int(len(test_ids)), **scored})
        print(f"  fold {fold}: AUC {scored['auc']:.4f}  "
              f"AUPRC {scored['auprc']:.4f}  ECE {scored['ece']:.4f}", flush=True)

        del fitted
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "cohort": "jiaxing",
        "protocol": f"in-domain {args.folds}-fold, patient-grouped, seed {args.seed}",
        "coverage": cov,
        "folds": folds,
        "fold_auc_mean": round(float(np.mean([f["auc"] for f in folds])), 4),
        "fold_auc_sd": round(float(np.std([f["auc"] for f in folds])), 4),
        "reference": REFERENCE,
    }

    covered = ~np.isnan(oof)
    if covered.all():
        auc, lo, hi = M.bootstrap_auc_ci(y, oof)
        summary["oof"] = {
            "n": int(len(y)),
            "auc": round(float(auc), 4),
            "auc_lo": lo,
            "auc_hi": hi,
        }
        np.save(out_dir / "jiaxing_oof_prob.npy", oof)
        (out_dir / "jiaxing_oof_ids.json").write_text(json.dumps(list(ids)))
    else:
        summary["oof"] = {
            "error": f"only {int(covered.sum())} of {len(y)} patients scored"
        }

    (out_dir / "jiaxing_train.json").write_text(json.dumps(summary, indent=2))

    print()
    print("  === in-domain vs transfer ===")
    print(f"  per-fold AUC      {summary['fold_auc_mean']:.4f} "
          f"+- {summary['fold_auc_sd']:.4f}")
    if "auc" in summary["oof"]:
        o = summary["oof"]
        print(f"  pooled OOF AUC    {o['auc']:.4f} [{o['auc_lo']:.4f}, {o['auc_hi']:.4f}]")
    print(f"  transferred M3    {REFERENCE['m3_transfer_from_thyroidxl']:.4f}")
    print(f"  frozen probe      {REFERENCE['frozen_imagenet_probe']:.4f}")
    print(f"  paper ThyUS2Path  {REFERENCE['paper_thyus2path'][0]:.3f}"
          f"-{REFERENCE['paper_thyus2path'][1]:.3f}")
    print(f"  wrote {out_dir / 'jiaxing_train.json'}")


if __name__ == "__main__":
    main()
