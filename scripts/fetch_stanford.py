"""Bring the Stanford Cine-clip release onto this machine, and nowhere else.

    python scripts/fetch_stanford.py --dest data/stanford \
        --token-file "C:/Users/Prachee Kashnyal/redivis_token.txt"

The clinical fields of this cohort are a 192-row table, not part of the HDF5,
and inspect_stanford.py --metadata already reads them in one request. This
script is for the pixels, which are the other 36.4 GB: the frame counts per
clip, and the image arm of the external check, both need them on disk.

The DUA matters here. This release is held under a Stanford AIMI data use
agreement in the user's name, so the file may not be re-uploaded anywhere --
not to Kaggle, not even as a private dataset, because that is redistribution
to a third party. Everything downstream of this download runs locally.

Redivis resumes a broken transfer, checks the md5 it published for the file,
and writes to a partial alongside the destination that only replaces it once
verified, so an interrupted run never leaves a half file looking whole. The
connection to Redivis has already failed its HTTP/3 handshake once in this
project and fallen back, so expect the transfer to be interrupted and simply
rerun this: a completed, verified file is detected and not fetched again.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

DATASET = "aimi.thyroid_ultrasound_cine_clip:2n5z"
VERSION = "1.0"
FILE = "dataset.hdf5"


def load_token(token_file: str | None) -> None:
    """Put the Redivis token in this process's environment, from a file.

    A file rather than an argument, because a token on the command line is
    written to shell history; and read per run rather than stored in the
    machine's environment, because a stale persistent variable has broken
    authentication in this project before and is hard to notice when it does.
    """
    if os.environ.get("REDIVIS_API_TOKEN"):
        return
    if not token_file:
        raise SystemExit(
            "No Redivis credential. Either set REDIVIS_API_TOKEN in the "
            "environment, or save the token to a file outside this "
            "repository and pass --token-file <path>.")
    p = Path(token_file)
    if not p.exists():
        raise SystemExit(f"token file {p} not found")
    token = p.read_text(encoding="utf-8-sig").strip()
    if "=" in token.splitlines()[0]:
        token = token.splitlines()[0].split("=", 1)[1].strip().strip("\"'")
    if not token:
        raise SystemExit(f"token file {p} is empty")
    os.environ["REDIVIS_API_TOKEN"] = token


def free_bytes(path: Path) -> int:
    import shutil
    return shutil.disk_usage(path).free


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/stanford",
                    help="directory for the release, kept to itself because "
                         "a downloaded file is untrusted data")
    ap.add_argument("--token-file",
                    help="file holding the Redivis API token, read for this "
                         "run only; keep it outside the repository")
    ap.add_argument("--headroom-gb", type=float, default=4.0,
                    help="free space to insist on beyond the file itself")
    args = ap.parse_args()

    load_token(args.token_file)
    import redivis

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / FILE

    # The file is reached through the release's Files table, which is where
    # its id, size and published md5 live.
    ds = (redivis.organization("aimi")
          .dataset(DATASET.split(".", 1)[1], version=VERSION))
    files = ds.table("Files")
    rows = files.to_arrow_table().to_pylist()
    match = [r for r in rows if r.get("file_name") == FILE]
    if not match:
        raise SystemExit(
            f"{FILE} is not listed in the release's Files table; it holds "
            + ", ".join(sorted(str(r.get('file_name')) for r in rows)))
    row = match[0]
    size = int(row["size"])
    f = files.file(FILE)

    need = size + int(args.headroom_gb * 1e9)
    have = free_bytes(dest)
    print(f"  {FILE}  {size / 1e9:.1f} GB")
    print(f"  md5 (published)  {row.get('md5_hash')}")
    print(f"  destination      {target}")
    print(f"  free space       {have / 1e9:.1f} GB "
          f"(need {need / 1e9:.1f} with headroom)")
    if have < need:
        raise SystemExit(
            f"not enough room: {have / 1e9:.1f} GB free, "
            f"{need / 1e9:.1f} GB wanted. Free some space, or pass --dest "
            f"on another drive.")
    print("\n  the DUA keeps this file on this machine: it is not to be "
          "re-uploaded anywhere\n")

    started = time.time()
    seen = 0

    def on_progress(n):
        nonlocal seen
        seen += n
        if seen <= 0:
            return
        el = max(time.time() - started, 1e-9)
        rate = seen / el / 1e6
        pct = 100.0 * seen / size
        eta = (size - seen) / (seen / el) / 60 if seen else 0
        sys.stdout.write(
            f"\r  {seen / 1e9:6.2f} / {size / 1e9:.1f} GB  {pct:5.1f}%  "
            f"{rate:6.1f} MB/s  eta {eta:5.1f} min   ")
        sys.stdout.flush()

    path = f.download(str(target), overwrite=False, progress=False,
                      on_progress=on_progress)
    el = (time.time() - started) / 60
    print(f"\n\n  verified against the published md5 by redivis")
    print(f"  {path}")
    print(f"  {Path(path).stat().st_size / 1e9:.1f} GB in {el:.1f} min")
    print("\n  next: python scripts/inspect_stanford.py --file "
          f"{target}  (frame counts per clip)")


if __name__ == "__main__":
    main()
