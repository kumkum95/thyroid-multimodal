"""Does ThyroidXL's 0.7776 survive deleting the lesion?

A frozen ImageNet EfficientNet-B0 with no thyroid training scores 0.7776 here
(patient-level, grouped CV, 739 patients). Controls A-D already cleared the
segmentation masks and the caliper overlays as the explanation. This script
attacks the remaining question directly, using the shipped nodule masks:

    none          unmodified frames. Reproduces the 0.7776 baseline.
    blank_nodule  the nodule is painted out with the frame's median grey.
                  Whatever survives is NOT the lesion's appearance.
    blank_shift   a copy of the same mask, translated away from the nodule, is
                  painted out instead. Same area, same shape, wrong place.
                  This is the control that makes blank_nodule readable: it
                  separates "the lesion mattered" from "occlusion hurts".
    nodule_only   everything OUTSIDE the nodule is painted out. Whatever
                  survives IS the lesion plus its silhouette.
    permute       baseline features against shuffled labels. Must land at
                  ~0.50 or the harness itself is broken.

CAVEAT, stated because it limits the conclusion: painting a region flat leaves
its silhouette behind, and a nodule's outline is itself diagnostic. So
blank_nodule is an upper bound on "signal without the lesion", not a clean
measurement of it. blank_shift bounds the other side. Also note the frames are
NOT tight nodule crops -- median nodule is 4.6% of a 532x727 frame -- so most
of what the backbone sees was never the lesion to begin with.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src import schema as S
from src.dataset import DataConfig, build_transforms
from src.model import build_backbone

ARMS = ["none", "blank_nodule", "blank_shift", "nodule_only",
        "inpaint_nodule", "copy_fill", "mask_canvas"]


def shift_mask(m: np.ndarray) -> np.ndarray:
    """Translate a mask clear of itself, staying inside the frame.

    Shifts horizontally by the bounding box width, toward whichever side has
    room. Overlap is reported by the caller so that a near-centred nodule,
    where this cannot fully escape, does not quietly weaken the control.
    """
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return m
    x0, x1 = int(xs.min()), int(xs.max())
    w = m.shape[1]
    bw = x1 - x0 + 1
    room_right, room_left = w - 1 - x1, x0
    dx = bw if room_right >= room_left else -bw
    dx = int(np.clip(dx, -x0, w - 1 - x1))
    return np.roll(m, dx, axis=1)


def shift_dx(m: np.ndarray) -> int:
    """The horizontal offset shift_mask would use."""
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return 0
    x0, x1 = int(xs.min()), int(xs.max())
    bw = x1 - x0 + 1
    dx = bw if (m.shape[1] - 1 - x1) >= x0 else -bw
    return int(np.clip(dx, -x0, m.shape[1] - 1 - x1))


def apply_arm(im: Image.Image, mask: np.ndarray, arm: str):
    """Return the modified frame and the fraction of pixels altered.

    FLAT FILLS LEAK. Painting a region one flat colour leaves its silhouette
    behind, and this cohort's nodule contour alone is worth AUC 0.9602
    (control B). Measured here: blank_nodule scored 0.9146, far ABOVE the
    0.7776 baseline -- deleting the lesion made the probe better, because it
    replaced noisy tissue with a clean rendering of the mask. So the flat-fill
    arms bound nothing about "signal without the lesion", and the two arms
    below exist to remove the lesion WITHOUT drawing its outline:

        inpaint_nodule  cv2 Telea inpainting reconstructs the region from its
                        surroundings. No flat patch, no hard contour.
        copy_fill       the pixel patch from the shifted location is pasted
                        over the nodule. Real speckle, matched local
                        statistics, and no region the backbone can read as a
                        drawn shape.

    They fail differently -- inpainting smears, copy_fill can paste a seam --
    so agreement between them is the thing to trust, not either alone.
    """
    if arm == "none":
        return im, 0.0
    a = np.asarray(im).copy()

    if arm == "mask_canvas":
        # The mask alone on black: zero tissue, zero texture, pure contour.
        # Whatever this scores is the ceiling the flat-fill arms were really
        # measuring, and it is the number that says what the shipped masks
        # give away by themselves through this very backbone.
        a[:] = 0
        a[mask] = 255
        return Image.fromarray(a), float(mask.mean())

    if arm == "inpaint_nodule":
        import cv2
        out = cv2.inpaint(a, (mask * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA)
        return Image.fromarray(out), float(mask.mean())

    if arm == "copy_fill":
        dx = shift_dx(mask)
        src = np.roll(a, -dx, axis=1)
        a[mask] = src[mask]
        return Image.fromarray(a), float(mask.mean())

    fill = int(np.median(np.asarray(im.convert("L"))))
    if arm == "blank_nodule":
        sel = mask
    elif arm == "blank_shift":
        sel = shift_mask(mask)
    elif arm == "nodule_only":
        sel = ~mask
    else:
        raise ValueError(arm)

    a[sel] = fill
    return Image.fromarray(a), float(sel.mean())


@torch.no_grad()
def embed(df, arm: str, mask_dir: Path, size: int, batch: int, device):
    backbone, _ = build_backbone("efficientnet_b0", pretrained=True)
    backbone = backbone.to(device).eval()
    tf = build_transforms(DataConfig(image_size=size), train=False)

    feats: dict[str, list] = {}
    painted, ious = [], []
    paths = df[S.IMAGE_PATH].tolist()
    iids = df[S.IMAGE_ID].tolist()
    pids = df[S.PATIENT_ID].tolist()

    for start in range(0, len(paths), batch):
        tens = []
        for p, iid in zip(paths[start:start + batch], iids[start:start + batch]):
            im = Image.open(p).convert("RGB")
            m = np.asarray(Image.open(mask_dir / iid)) > 0
            if m.shape != np.asarray(im).shape[:2]:
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255)
                               .resize(im.size, Image.NEAREST)) > 0
            if arm == "blank_shift":
                sm = shift_mask(m)
                union = int((m | sm).sum())
                ious.append(float((m & sm).sum() / union) if union else 0.0)
            out, frac = apply_arm(im, m, arm)
            painted.append(frac)
            tens.append(tf(out))
        vecs = backbone(torch.stack(tens).to(device)).float().cpu().numpy()
        for pid, v in zip(pids[start:start + batch], vecs):
            feats.setdefault(pid, []).append(v)
        if start % (batch * 10) == 0:
            print(f"    [{arm}] {start}/{len(paths)}", flush=True)

    order = sorted(feats)
    X = np.stack([np.mean(feats[p], axis=0) for p in order])
    stats = {"painted_frac_mean": round(float(np.mean(painted)), 4)}
    if ious:
        stats["shifted_mask_iou_mean"] = round(float(np.mean(ious)), 4)
    return X, order, stats


def grouped_auc(X, y, folds):
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups=np.arange(len(y))):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return float(roc_auc_score(y, oof))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/thyroidxl_images")
    ap.add_argument("--masks", default="data/thyroidxl_masks/test/masks")
    ap.add_argument("--split", default="test")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--cache", default="outputs/probe/cache")
    ap.add_argument("--out", default="outputs/probe")
    args = ap.parse_args()

    from src import data as D
    df = D.load_thyroidxl(args.root, args.split)
    labels = df.groupby(S.PATIENT_ID)[S.LABEL].first()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    # Cached arrays are named by arm and size only, so a run on a different
    # split would silently overwrite another split's features and every number
    # downstream would move without anything complaining. Stamp the directory
    # with the split it was built from and refuse to mix.
    stamp = cache / "_split.json"
    if stamp.exists():
        was = json.loads(stamp.read_text())["split"]
        if was != args.split:
            raise SystemExit(
                f"{cache} holds '{was}' features; refusing to write '{args.split}' "
                f"over them. Use a different --cache directory.")
    else:
        stamp.write_text(json.dumps({"split": args.split}))
    print(f"  {len(df)} frames, {df[S.PATIENT_ID].nunique()} patients on {device}")

    results, extra = {}, {}
    for arm in args.arms:
        npy = cache / f"{arm}_{args.image_size}.npy"
        ids = cache / f"{arm}_{args.image_size}_ids.json"
        if npy.exists() and ids.exists():
            X = np.load(npy)
            order = json.loads(ids.read_text())
            print(f"  [{arm}] cached")
        else:
            X, order, st = embed(df, arm, Path(args.masks),
                                 args.image_size, args.batch_size, device)
            np.save(npy, X)
            ids.write_text(json.dumps(order))
            extra[arm] = st
        y = labels.reindex(order).to_numpy()
        results[arm] = round(grouped_auc(X, y, args.folds), 4)
        print(f"  {arm:14s} AUC {results[arm]:.4f}  {extra.get(arm, '')}", flush=True)

    # Label permutation on the unmodified features: a harness check, not an
    # ablation. If this is not ~0.50 nothing above means anything.
    if "none" in args.arms:
        X = np.load(cache / f"none_{args.image_size}.npy")
        order = json.loads((cache / f"none_{args.image_size}_ids.json").read_text())
        y = labels.reindex(order).to_numpy()
        rng = np.random.default_rng(0)
        perms = [grouped_auc(X, rng.permutation(y), args.folds) for _ in range(5)]
        results["permute (mean of 5)"] = round(float(np.mean(perms)), 4)
        print(f"  permute        AUC {np.mean(perms):.4f} "
              f"(min {min(perms):.4f}, max {max(perms):.4f})")

    summary = {
        "cohort": "thyroidxl", "split": args.split,
        "probe": "frozen ImageNet efficientnet_b0 + logistic regression",
        "image_size": args.image_size,
        "n_patients": int(len(labels)),
        "arm_auc": results, "arm_stats": extra,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"thyroidxl_ablation_{args.split}.json").write_text(
        json.dumps(summary, indent=2))
    print("\n" + json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
