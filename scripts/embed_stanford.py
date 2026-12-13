"""Embed the Stanford Cine-clip frames with the same frozen backbone as ThyroidXL.

    python scripts/embed_stanford.py --file data/stanford/dataset.hdf5

The point of this cohort is to ask whether AWARE's mechanism reappears outside
the cohort it was built on. That question only has an answer if the image side
is produced the same way, so this reproduces the ThyroidXL recipe exactly:
torchvision's ImageNet-pretrained EfficientNet-B0 with the classifier removed,
frames resized to 256 and normalised with the ImageNet statistics, no
fine-tuning, and a plain mean over a nodule's frames to reach one 1280-vector
per nodule. Any deviation would make the two cohorts incomparable and the
replication meaningless.

The release ships segmentation masks in the same file, as a `mask` dataset
beside `image`. This script never opens it. On ThyroidXL the mask alone, drawn
on a black canvas, scores far above the real image through this very backbone,
so a mask that leaks into features would produce a flattering external number
that means nothing. We read `image`, `annot_id` and `frame_num`, and nothing
else.

Nodules carry between 11 and 442 frames. Mean pooling over whatever is present
is the ThyroidXL analogue, so it is the default; --max-frames takes an evenly
spaced subsample instead, for a faster pass.

Output is written next to the other probe caches and keyed by frame policy and
size, so two policies cannot overwrite each other.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def frame_index(aid: np.ndarray, max_frames: int | None) -> dict[str, np.ndarray]:
    """Nodule -> the row indices of the frames to embed, in file order."""
    order: dict[str, list[int]] = {}
    for i, a in enumerate(aid):
        order.setdefault(a, []).append(i)
    out = {}
    for a, rows in order.items():
        r = np.asarray(rows)
        if max_frames and len(r) > max_frames:
            r = r[np.linspace(0, len(r) - 1, max_frames).round().astype(int)]
        out[a] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/stanford/dataset.hdf5")
    ap.add_argument("--image-size", type=int, default=256,
                    help="must match the ThyroidXL cache to be comparable")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-frames", type=int, default=0,
                    help="0 means every frame, as on ThyroidXL")
    ap.add_argument("--out", default="outputs/probe/cache_stanford")
    args = ap.parse_args()

    import h5py
    import torch
    from PIL import Image
    from src.dataset import DataConfig, build_transforms
    from src.model import build_backbone

    path = Path(args.file)
    if not path.exists():
        print(f"  {path} not found -- run scripts/fetch_stanford.py first")
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, dim = build_backbone("efficientnet_b0", pretrained=True)
    backbone = backbone.to(device).eval()
    tf = build_transforms(DataConfig(image_size=args.image_size), train=False)
    print(f"  frozen efficientnet_b0, {dim}-d, on {device}")

    with h5py.File(path, "r") as h5:
        if "image" not in h5:
            print("  no 'image' dataset in this file")
            return 1
        aid = np.array([s.decode() for s in h5["annot_id"][:]])
        images = h5["image"]
        n_frames, height, width = images.shape
        print(f"  {n_frames} frames of {height}x{width}, "
              f"{len(set(aid))} nodules")
        print("  the 'mask' dataset in this file is not opened\n")

        idx = frame_index(aid, args.max_frames or None)
        nodules = sorted(idx)
        total = sum(len(v) for v in idx.values())
        print(f"  embedding {total} frames "
              f"({'all' if not args.max_frames else args.max_frames} per nodule)")

        feats = np.zeros((len(nodules), dim), dtype=np.float32)
        started, done = time.time(), 0
        with torch.no_grad():
            for k, a in enumerate(nodules):
                rows = idx[a]
                acc = np.zeros(dim, dtype=np.float64)
                for s in range(0, len(rows), args.batch_size):
                    chunk = rows[s:s + args.batch_size]
                    # h5py wants an increasing selection; file order already is
                    raw = images[np.sort(chunk), :, :]
                    batch = torch.stack([
                        tf(Image.fromarray(fr).convert("RGB")) for fr in raw])
                    v = backbone(batch.to(device)).float().cpu().numpy()
                    acc += v.sum(axis=0)
                    done += len(chunk)
                feats[k] = (acc / len(rows)).astype(np.float32)
                if k % 10 == 0 or k == len(nodules) - 1:
                    el = max(time.time() - started, 1e-9)
                    eta = (total - done) / (done / el) / 60 if done else 0
                    print(f"    nodule {k + 1}/{len(nodules)}  "
                          f"{done}/{total} frames  "
                          f"{done / el:5.1f} fps  eta {eta:5.1f} min",
                          flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"all_{args.image_size}" if not args.max_frames \
        else f"sub{args.max_frames}_{args.image_size}"
    np.save(out / f"{tag}.npy", feats)
    (out / f"{tag}_ids.json").write_text(json.dumps(nodules), encoding="utf-8")
    (out / f"{tag}_meta.json").write_text(json.dumps({
        "source": str(path),
        "backbone": "frozen ImageNet efficientnet_b0, torchvision weights",
        "image_size": args.image_size,
        "frames_per_nodule": "all" if not args.max_frames
                             else f"{args.max_frames}, evenly spaced",
        "pooling": "mean over a nodule's frames",
        "mask_used": False,
        "nodules": len(nodules),
        "frames_embedded": int(total),
        "minutes": round((time.time() - started) / 60, 1),
    }, indent=1), encoding="utf-8")
    print(f"\n  {out / (tag + '.npy')}  {feats.shape}")
    print(f"  {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
