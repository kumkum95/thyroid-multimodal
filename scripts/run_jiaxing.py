"""Zero-shot transport of the image model to the Jiaxing cohort.

    python scripts/run_jiaxing.py --data data/jiaxing_raw

Gap 5, image half. Every result in this project so far rests on one cohort, so
the first question a reviewer asks is whether any of it survives leaving
ThyroidXL. This answers that for M3 and only for M3: the Jiaxing release ships
no age, no sex and no TI-RADS, so there is nothing here to fuse and M4-M6
cannot be evaluated. See src/jiaxing.py for what was measured in the release.

Nothing is retrained. The three M3 checkpoints are loaded as they were, and the
calibration temperature and operating threshold come from ThyroidXL's
*validation* split, exactly as they were fitted. Refitting either on Jiaxing
would convert a transport test into an in-domain one and is the usual way an
"external validation" ends up optimistic.

Two shifts are measured separately, because they fail differently:

  discrimination  AUC and AUPRC, which ignore the threshold entirely
  calibration     ECE, and the sensitivity/specificity the ThyroidXL threshold
                  actually delivers here

A model can transport its ranking and still be unusable at the shipped
threshold. ThyroidXL's test prevalence is 0.478 against Jiaxing's 0.622, a
14.5-point shift on top of a different country, scanner and referral pathway,
so the two are reported apart rather than averaged into one verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import metrics as M
from src import schema as S
from src.jiaxing import coverage, load_cohort, missing_images
from src.model import build_model
from src.train import TrainConfig, make_loader, predict

# ThyroidXL test, same patients and protocol, for the side-by-side.
THYROIDXL_M3 = {
    "per_seed": [0.9421, 0.9287, 0.9373],
    "mean": 0.9360,
    "ensemble": 0.9464,
    "prevalence": 0.4777,
}


def load_fitted(runs: Path, seed: int, cfg: TrainConfig, device: torch.device,
                results: dict) -> dict:
    """Rebuild a trained M3 exactly as it was, with its own temperature."""
    ckpt = runs / f"M3_seed{seed}_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"{ckpt} not found. Pull the Kaggle run output first "
            "(python scripts/kaggle_push.py --pull)."
        )
    run = next(
        (r for r in results["runs"] if r["config"] == "M3" and r["seed"] == seed),
        None,
    )
    if run is None:
        raise ValueError(f"results.json has no M3 seed {seed}")

    model = build_model(
        "M3", backbone=cfg.backbone, pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return {
        "model": model,
        # M3 reads no clinical fields, so there is no FeatureSpec to restore.
        "specs": (None, None),
        "temperature": float(run["temperature"]),
        "threshold": float(run["threshold"]),
        "device": device,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/jiaxing_raw")
    ap.add_argument("--runs", default="outputs/kaggle/outputs/image")
    ap.add_argument("--out", default="outputs/jiaxing")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--max-images", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0,
                    help="patients to keep, for a smoke test only")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = Path(args.runs)

    df = load_cohort(args.data)
    cov = coverage(df)
    print("Jiaxing cohort")
    for k, v in cov.items():
        print(f"  {k}: {v}")
    print(f"  dropped unlabelled: {df.attrs['dropped_unlabelled_patients']}")
    print(f"  csv drift: {df.attrs['csv_drift']}")

    absent = missing_images(df)
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} image files named by the loader are not on disk, "
            f"e.g. {absent[:3]}. Scoring over placeholders would report AUCs "
            "computed on noise."
        )

    if args.limit:
        keep = df[S.PATIENT_ID].drop_duplicates().head(args.limit)
        df = df[df[S.PATIENT_ID].isin(keep)].copy()
        print(f"  LIMITED to {df[S.PATIENT_ID].nunique()} patients (smoke test)")

    results = json.loads((runs / "results.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {device}")

    cfg = TrainConfig(
        config="M3",
        backbone=args.backbone,
        image_size=args.image_size,
        max_images=args.max_images,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    loader = make_loader(df, (None, None), cfg, train=False)

    per_seed, probs, ids_ref = [], [], None
    for seed in args.seeds:
        fitted = load_fitted(runs, seed, cfg, device, results)
        logits, labels, ids, _ = predict(fitted["model"], loader, device)
        prob = 1 / (1 + np.exp(-logits / fitted["temperature"]))
        report = M.evaluate(labels, prob, threshold=fitted["threshold"])

        if ids_ref is None:
            ids_ref, y = ids, labels
        elif ids != ids_ref:
            raise ValueError("patient order changed between seeds")
        probs.append(prob)

        row = {"seed": seed, **report.as_dict(),
               "temperature": fitted["temperature"],
               "threshold": fitted["threshold"]}
        per_seed.append(row)
        np.save(out_dir / f"M3_seed{seed}_jiaxing_prob.npy", prob)
        print(f"  M3 seed {seed}: AUC {row['auc']:.4f}  AUPRC {row['auprc']:.4f}  "
              f"ECE {row['ece']:.4f}  sens {row['sensitivity']:.4f}  "
              f"spec {row['specificity']:.4f}")

    ens = np.mean(probs, axis=0)
    ens_auc, ens_lo, ens_hi = M.bootstrap_auc_ci(y, ens)
    thr = float(np.mean([r["threshold"] for r in per_seed]))
    ens_report = M.evaluate(y, ens, threshold=thr)

    aucs = [r["auc"] for r in per_seed]
    summary = {
        "cohort": "jiaxing",
        "coverage": cov,
        "per_seed": per_seed,
        "mean_auc": round(float(np.mean(aucs)), 4),
        "sd_auc": round(float(np.std(aucs)), 4),
        "ensemble": {**ens_report.as_dict(), "auc_lo": ens_lo, "auc_hi": ens_hi},
        "thyroidxl_reference": THYROIDXL_M3,
        "auc_drop_vs_thyroidxl": round(
            THYROIDXL_M3["ensemble"] - float(ens_auc), 4
        ),
    }
    (out_dir / "jiaxing.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "M3_jiaxing_ids.json").open("w") as f:
        json.dump(ids_ref, f)

    print()
    print("  === transport ===")
    print(f"  M3 mean AUC   {summary['mean_auc']:.4f} +- {summary['sd_auc']:.4f}")
    print(f"  M3 ensemble   {ens_auc:.4f} [{ens_lo:.4f}, {ens_hi:.4f}]")
    print(f"  ThyroidXL     {THYROIDXL_M3['ensemble']:.4f}  "
          f"(drop {summary['auc_drop_vs_thyroidxl']:+.4f})")
    print(f"  at the ThyroidXL threshold: sens {ens_report.sensitivity:.4f}  "
          f"spec {ens_report.specificity:.4f}  ECE {ens_report.ece:.4f}")
    print(f"  wrote {out_dir / 'jiaxing.json'}")


if __name__ == "__main__":
    main()
