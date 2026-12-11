"""What is actually inside the Stanford Cine-clip release, before trusting it.

    python scripts/inspect_stanford.py --redivis "redivis://aimi.thyroid_ultrasound_cine_clip:2n5z:v1_0.files:f7ah/dataset.hdf5"
    python scripts/inspect_stanford.py --file <dir>/dataset.hdf5

Four questions decide whether this cohort can serve as external validation for
multimodal work, and none should be answered from memory:

  1. Is a TI-RADS category recorded? Without it there is no clinical field a
     radiologist read off the pixels, so the availability experiment has
     nothing to hide and this cohort is image-plus-label like the others.
  2. Are age and sex recorded? They are the fields that never go missing, and
     the arm that survives an empty record leans on them.
  3. What is the label -- pathology, cytology, or something derived from
     TI-RADS? The last would make any model taking TI-RADS as an input
     circular, which is the defect that rules out DDTI.
  4. How many patients, and how many frames each? Bag size drove the in-domain
     failure on Jiaxing and has to be known before anything is trained.

Questions 1 to 3 are answered by the release's own `metadata` table, which is
tabular and 192 rows long -- use --metadata, which takes seconds:

    python scripts/inspect_stanford.py --metadata aimi.thyroid_ultrasound_cine_clip:2n5z

Question 4 needs the HDF5, and --redivis streams it rather than downloading
36 GB: HDF5 is random-access, so h5py fetches only the metadata blocks it
needs. That route is correct but impractically slow against Redivis, which
mints a fresh signed URL per request and expires it after 15 minutes, so a
structure walk of several hundred blocks outlives its own credentials. For
frame counts, download the file once under the DUA and use --file.

Credentials: set REDIVIS_API_TOKEN in the environment. Do not pass a token on
the command line, where it would be recorded in shell history.

Nothing is written, and no patient-level value is printed -- only shapes,
dtypes, field names, completeness and the spread of categorical fields.
"""

from __future__ import annotations

import argparse
import io
import os
from collections import Counter
from pathlib import Path

MAX_PREVIEW = 24          # distinct values of a categorical field to show
BIG = 50_000              # rows above this are sampled rather than read whole
BLOCK = 4 << 20           # 4 MiB: the unit fetched and cached per remote read
MAX_CACHED_BLOCKS = 256   # 1 GiB ceiling on the cache, evicted oldest first


class BlockCached(io.BufferedIOBase):
    """A seekable read-through cache over a Redivis file, in bounded ranges.

    h5py walks a file's metadata in many small scattered reads. Served one
    request each, that is unusable over a network; served from aligned blocks
    fetched once and kept, it is quick, and only the blocks the reader
    actually touches are ever fetched -- which is the point of opening a 36 GB
    file remotely at all.

    Each block is its own `Range: bytes=start-end` request. Seeking the
    library's own stream instead would leave it asking for `bytes=start-`,
    open-ended to the end of the file, and the HTTP layer sizes its buffer for
    what it was promised: on a 36 GB file that is an immediate MemoryError.

    The cache is capped and evicted first-in-first-out, so a full pass over the
    pixels later cannot grow it without bound.
    """

    def __init__(self, rfile, size: int, block: int = BLOCK,
                 max_blocks: int = MAX_CACHED_BLOCKS):
        self._f, self._size, self._block = rfile, size, block
        self._max = max_blocks
        self._cache: dict[int, bytes] = {}
        self._pos = 0
        self.blocks_fetched = 0

    def _fetch(self, idx: int) -> bytes:
        if idx not in self._cache:
            start = idx * self._block
            end = min(start + self._block, self._size) - 1   # inclusive
            with self._f.open("rb", start_byte=start, end_byte=end) as s:
                data = s.read()
            if len(self._cache) >= self._max:
                self._cache.pop(next(iter(self._cache)))
            self._cache[idx] = data
            self.blocks_fetched += 1
        return self._cache[idx]

    def read(self, size=-1):
        if size is None or size < 0:
            size = self._size - self._pos
        size = max(0, min(size, self._size - self._pos))
        out = bytearray()
        while size > 0:
            idx, off = divmod(self._pos, self._block)
            chunk = self._fetch(idx)[off:off + size]
            if not chunk:
                break
            out += chunk
            self._pos += len(chunk)
            size -= len(chunk)
        return bytes(out)

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)

    def seek(self, offset, whence=os.SEEK_SET):
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos,
                os.SEEK_END: self._size}[whence]
        self._pos = max(0, min(base + offset, self._size))
        return self._pos

    def tell(self):
        return self._pos

    def seekable(self):
        return True

    def readable(self):
        return True

    @property
    def megabytes_fetched(self) -> float:
        return self.blocks_fetched * self._block / 1e6


def load_token(token_file: str | None) -> None:
    """Put the Redivis token in this process's environment, from a file.

    A file rather than an argument, because a token on the command line is
    written to shell history; and read per run rather than stored in the
    machine's environment, because a stale persistent variable has broken
    authentication in this project before and is hard to notice when it does.
    """
    if os.environ.get("REDIVIS_API_TOKEN"):
        return
    if token_file:
        p = Path(token_file)
        if not p.exists():
            raise SystemExit(f"token file {p} not found")
        token = p.read_text(encoding="utf-8").strip()
        if not token:
            raise SystemExit(f"token file {p} is empty")
        os.environ["REDIVIS_API_TOKEN"] = token
        return
    raise SystemExit(
        "No Redivis credential. Either set REDIVIS_API_TOKEN in the "
        "environment, or save the token to a file outside this repository "
        "and pass --token-file <path>. Do not pass the token itself on the "
        "command line, where it is recorded in shell history.")


def summarise_redivis_table(ref: str, table: str = "metadata") -> None:
    """Summarise a tabular companion of the release, without the HDF5.

    The clinical fields of this cohort are not inside the 36 GB file at all --
    they are a 192-row Redivis table beside it. Reading that answers whether
    TI-RADS, age, sex and a pathology label are recorded, in one request.
    """
    import redivis
    org, _, ds = ref.partition(".")
    name, _, version = ds.partition("@")
    t = (redivis.organization(org)
         .dataset(name, version=version or "current")
         .table(table))
    rows = t.to_arrow_table().to_pylist()
    if not rows:
        raise SystemExit(f"table {table} is empty")
    print(f"  {ref} / {table}: {len(rows)} rows, "
          f"{len(rows[0])} fields\n")
    for field in rows[0]:
        vals = [r[field] for r in rows]
        missing = sum(v is None for v in vals)
        present = [v for v in vals if v is not None]
        distinct = len(set(present))
        head = f"    {field:24s} missing {missing:4d}  distinct {distinct:4d}"
        if distinct == len(present) and distinct > MAX_PREVIEW:
            print(f"{head}  (an identifier)")
        elif distinct <= MAX_PREVIEW:
            counts = Counter(present)
            spread = "  ".join(f"{k}:{n}" for k, n in
                               sorted(counts.items(), key=lambda kv: str(kv[0])))
            print(f"{head}  {spread}")
        elif all(isinstance(v, (int, float)) for v in present):
            print(f"{head}  min {min(present)}  max {max(present)}  "
                  f"mean {sum(present) / len(present):.1f}")
        else:
            print(head)


def open_remote(uri: str):
    """Open a Redivis-hosted file as a seekable, block-cached stream."""
    import redivis
    rest = uri[len("redivis://"):] if uri.startswith("redivis://") else uri
    table_ref, _, file_path = rest.partition("/")
    if not file_path:
        raise SystemExit(
            "the URI needs a file after the table reference, e.g. "
            "redivis://<table>/dataset.hdf5")
    f = redivis.table(table_ref).file(file_path)
    info = f.get()
    size = int(getattr(info, "properties", {}).get("size")
               or getattr(f, "properties", {}).get("size") or 0)
    if not size:
        raise SystemExit("could not read the file's size from Redivis")
    print(f"  redivis://{table_ref}/{file_path}  ({size / 1e9:.1f} GB)")
    print("  streaming: only the metadata blocks h5py asks for are fetched\n")
    return BlockCached(f, size), size


def describe_value(v) -> str:
    try:
        if isinstance(v, bytes):
            return v.decode("utf-8", "replace")[:60]
        return str(v)[:60]
    except Exception:
        return "<unreadable>"


def summarise_table(h5, name) -> None:
    """Field names, completeness and value spread for a small table."""
    import numpy as np
    d = h5[name]
    if not d.dtype.names:
        return
    n = d.shape[0]
    data = d[:] if n <= BIG else d[:BIG]
    print(f"\n  table {name}  rows={n}  fields={len(d.dtype.names)}"
          + ("" if n <= BIG else f"  (first {BIG} summarised)"))
    for f in d.dtype.names:
        col = data[f]
        if col.dtype.kind in "SUO":
            vals = [describe_value(x) for x in col]
            present = sum(1 for v in vals
                          if v not in ("", "nan", "None", "NaN"))
            c = Counter(vals)
            spread = (dict(c.most_common(MAX_PREVIEW)) if len(c) <= MAX_PREVIEW
                      else f"{len(c)} distinct")
            print(f"    {f:26s} text  present {present}/{len(vals)}  {spread}")
        else:
            arr = np.asarray(col, dtype=float)
            ok = np.isfinite(arr)
            if ok.any():
                print(f"    {f:26s} num   present {int(ok.sum())}/{len(arr)}"
                      f"  min {arr[ok].min():.4g}"
                      f"  median {np.median(arr[ok]):.4g}"
                      f"  max {arr[ok].max():.4g}")
            else:
                print(f"    {f:26s} num   present 0/{len(arr)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", help="a local dataset.hdf5, in its own folder")
    src.add_argument("--redivis", help="a redivis:// URI ending in the file")
    src.add_argument("--metadata",
                     help="a redivis dataset reference, e.g. "
                          "aimi.thyroid_ultrasound_cine_clip:2n5z -- reads the "
                          "release's tabular metadata instead of the HDF5")
    ap.add_argument("--token-file",
                    help="file holding the Redivis API token, read for this "
                         "run only; keep it outside the repository")
    args = ap.parse_args()

    if args.metadata:
        load_token(args.token_file)
        summarise_redivis_table(args.metadata)
        print("\n  nothing was written, and the 36 GB file was not touched")
        return

    try:
        import h5py
    except ImportError:
        raise SystemExit("h5py is not installed: python -m pip install h5py")

    handle = None
    if args.file:
        p = Path(args.file)
        if not p.exists():
            raise SystemExit(f"{p} not found")
        print(f"  {p}  ({p.stat().st_size / 1e9:.1f} GB)\n")
        source = p
    else:
        load_token(args.token_file)
        handle, _ = open_remote(args.redivis)
        source = handle

    with h5py.File(source, "r") as h5:
        if h5.attrs:
            print("  file attributes")
            for k, v in h5.attrs.items():
                print(f"    {k:26s} {describe_value(v)}")
            print()

        groups, datasets = [], []
        h5.visititems(lambda n, o: (datasets if isinstance(o, h5py.Dataset)
                                    else groups).append((n, o)))
        print(f"  structure: {len(groups)} groups, {len(datasets)} datasets")
        for n, _ in groups:
            print(f"    [group]  {n}")
        for n, o in datasets:
            print(f"    [data ]  {n:42s} {str(o.shape):18s} {o.dtype}")

        print("\n  tables with named fields, summarised")
        found = False
        for n, o in datasets:
            if o.dtype.names and len(o.shape) == 1:
                summarise_table(h5, n)
                found = True
        if not found:
            print("    none -- clinical fields may be plain parallel arrays "
                  "above, in attributes, or in a sidecar file")

    if handle is not None:
        print(f"\n  fetched {handle.megabytes_fetched:.1f} MB of the file")
    print("  nothing was written, and no pixel array was read")


if __name__ == "__main__":
    main()
