"""Is there learnable image signal in Jiaxing at all?

    python scripts/run_jiaxing_probe.py

M3 transports to Jiaxing at AUC 0.548, barely above chance, and the reload
path is known-good: it reproduces ThyroidXL's own 0.9421/0.9287/0.9373. That
leaves two very different readings, and they cannot be told apart from the
transfer number alone:

    (a) the cohort carries image signal and our model fails to transport it
    (b) the cohort carries little image signal, so no model would do better

This bounds the answer cheaply, without training anything. A frozen
ImageNet-pretrained EfficientNet-B0 -- the same backbone, with none of our
thyroid training -- supplies 1280-d features, mean-pooled per patient, and a
logistic regression is cross-validated with patient grouping.

The probe is a weak learner, so a low score does not prove (b). But a probe
score well ABOVE our transferred 0.548 does establish that generic ImageNet
features beat our thyroid-trained model on this cohort, which is a much
stronger statement about transport than the transfer number by itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src import schema as S
from src.dataset import DataConfig, build_transforms
from src.jiaxing import load_cohort
from src.model import build_backbone


@torch.no_grad()
def embed(df, size: int, batch: int, device, crop: bool = False,
          level: str = "patient") -> tuple[np.ndarray, np.ndarray, list]:
    """Patient-level mean of frozen ImageNet features."""
    from PIL import Image

    from src.uscrop import crop_image

    backbone, dim = build_backbone("efficientnet_b0", pretrained=True)
    backbone = backbone.to(device).eval()
    tf = build_transforms(DataConfig(image_size=size), train=False)

    def load(path: str) -> Image.Image:
        im = Image.open(path)
        if crop:
            im = crop_image(im)
        return im.convert("RGB")

    feats: dict[str, list] = {}
    paths = df[S.IMAGE_PATH].tolist()
    pids = df[S.PATIENT_ID].tolist()
    for start in range(0, len(paths), batch):
        chunk = paths[start:start + batch]
        batch_t = torch.stack([tf(load(p)) for p in chunk])
        out = backbone(batch_t.to(device)).float().cpu().numpy()
        for pid, vec in zip(pids[start:start + batch], out):
            feats.setdefault(pid, []).append(vec)
        if start % (batch * 40) == 0:
            print(f"    {start}/{len(paths)} images", flush=True)

    order = sorted(feats)
    labels = df.groupby(S.PATIENT_ID)[S.LABEL].first()

    if level in ("image", "image-grouped"):
        # One row per frame, and the patient id is returned as the group key so
        # the caller can choose to ignore it. Ignoring it is the leak.
        X = np.stack([v for p in order for v in feats[p]])
        y = np.array([labels[p] for p in order for _ in feats[p]])
        groups = [p for p in order for _ in feats[p]]
        return X, y, groups

    X = np.stack([np.mean(feats[p], axis=0) for p in order])
    y = labels.reindex(order).to_numpy()
    return X, y, order


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None,
                    help="defaults per --cohort")
    ap.add_argument("--cohort", default="jiaxing",
                    choices=["jiaxing", "thyroidxl"],
                    help="thyroidxl runs the SAME probe on the home cohort, "
                         "which is the only way to read a Jiaxing probe score: "
                         "it says what generic ImageNet features are worth here")
    ap.add_argument("--split", default="test", help="thyroidxl split")
    ap.add_argument("--crop", action="store_true",
                    help="crop the scan region out of the frame first "
                         "(src/uscrop.py)")
    ap.add_argument("--split-level", default="patient",
                    choices=["patient", "image-grouped", "image"],
                    help="patient: mean-pooled, one row per patient. "
                         "image-grouped: one row per frame, still grouped by "
                         "patient. image: one row per frame with grouping OFF "
                         "-- a patient's frames straddle the split, which "
                         "leaks; included only to size that leak")
    ap.add_argument("--tag", default=None, help="output filename stem")
    ap.add_argument("--out", default="outputs/jiaxing")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cohort == "jiaxing":
        df = load_cohort(args.data or "data/jiaxing_raw")
    else:
        from src import data as D
        df = D.load_thyroidxl(args.data or "data/thyroidxl_images", args.split)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  {args.cohort}: embedding {len(df)} images on {device} "
          f"at {args.image_size}px, crop={args.crop}", flush=True)
    X, y, order = embed(df, args.image_size, args.batch_size, device,
                        crop=args.crop, level=args.split_level)
    print(f"  {X.shape[0]} patients, {X.shape[1]}-d, prevalence {y.mean():.4f}")

    # Three protocols, and the differences between them are the measurement.
    #
    #   patient        one row per patient (features mean-pooled), grouped --
    #                  the protocol used everywhere else in this repo
    #   image-grouped  one row per FRAME, still grouped by patient, so a
    #                  patient's frames stay on one side of the split. Honest,
    #                  and isolates "scoring frames" from "leaking patients"
    #   image          one row per frame, grouping DISABLED. A patient's nine
    #                  frames land on both sides. This is the leak, included
    #                  only to measure how big it is on this cohort
    #
    # At patient level one patient is already one row, so arange() is the
    # patient key. At image level `order` carries each frame's patient.
    if args.split_level == "image-grouped":
        codes = {p: i for i, p in enumerate(dict.fromkeys(order))}
        groups = np.array([codes[p] for p in order])
        print(f"  image-grouped: {len(y)} frames, {len(codes)} patient groups")
    elif args.split_level == "image":
        groups = np.arange(len(y))
        print(f"  image-level: {len(y)} frames, grouping DISABLED (leaky)")
    else:
        groups = np.arange(len(y))

    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=0)
    oof = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X, y, groups=groups):
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=0.1)
        clf.fit(scaler.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(scaler.transform(X[te]))[:, 1]

    auc = float(roc_auc_score(y, oof))
    summary = {
        "cohort": args.cohort,
        "split": args.split if args.cohort == "thyroidxl" else None,
        "probe": "frozen ImageNet efficientnet_b0 + logistic regression",
        "crop": bool(args.crop),
        "image_size": int(args.image_size),
        "split_level": args.split_level,
        "n_rows": int(len(y)),
        "n_patients": int(len(set(order))),
        "prevalence": round(float(y.mean()), 4),
        "grouped_cv_auc": round(auc, 4),
    }
    if args.cohort == "jiaxing":
        summary["m3_transfer_auc"] = 0.5483
        summary["probe_minus_transfer"] = round(auc - 0.5483, 4)

    tag = args.tag or (
        f"{args.cohort}_probe_{args.image_size}"
        + ("_crop" if args.crop else "")
        + ("" if args.split_level == "patient" else f"_{args.split_level}")
    )
    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
