"""Jiaxing cohort loader: external test of the image model only.

Hou et al., "An ultrasonography of thyroid nodules dataset with pathological
diagnosis annotation for deep learning", Sci Data 11:1272 (2024).
doi:10.1038/s41597-024-04156-5, data at doi:10.6084/m9.figshare.27021604,
CC BY 4.0. Second Affiliated Hospital of Jiaxing University, 2019-2022.

WHAT IS ACTUALLY IN THE RELEASE
-------------------------------
Measured from the two archives, not taken from the paper. The four CSVs carry
exactly three columns between them:

    batch{1,2}_image.csv        patient_name, path
    batch{1,2}_image_label.csv  patient_name, histo_label

There is NO age, NO sex and NO TI-RADS. The paper's Data Records section says
"the demographic and histological label information can be matched using the
corresponding case name in the .csv files", but no demographic field shipped;
Table 1's age bins and sex split are cohort aggregates only. So this cohort can
test M3 and nothing else -- there is no clinical variable here to fuse, and the
fusion result (M5) gets no external test from it.

What it does have, and what TN3K, TN5000 and UD-TN do not, is a real patient
key. That makes this the only large external cohort where the evaluation can be
patient-grouped rather than image-level and therefore optimistic.

Counts measured on download, all matching the paper:

    batch1   6005 images   601 patients   383 malignant / 218 benign
    batch2   2503 images   241 patients   141 malignant / 100 benign
    total    8508 images   842 patients   524 malignant (62.2%) / 318 benign

TWO TRAPS, BOTH LOAD-BEARING
----------------------------
1. Patient ids collide across batches. batch1 numbers 0-600 and batch2 numbers
   0-241, so every one of batch2's 241 ids already exists in batch1. Naively
   concatenating the two gives 601 "patients" instead of 842 and silently fuses
   241 distinct people into other people's bags -- which would also leak across
   any patient-level split. Ids are therefore namespaced by batch.

2. One batch2 patient (id 200) has images but no histopathology label: 242
   patients on disk against the label CSV's 241. That patient's 8 images are
   dropped. Defaulting it to benign would add a fake negative to the majority
   class.

3. batch1_image.csv is STALE. It lists 2607 filenames that did not ship, and
   2607 shipped files are absent from it. Both lists are 6005 long, so a count
   check passes and a membership check does not -- which is exactly the kind of
   agreement that gets mistaken for validation. Images are therefore enumerated
   from the dataset directory and the patient read off the filename prefix,
   which the CSVs confirm is the patient id in 8508 of 8508 rows. batch2's CSV
   matches its directory exactly.

BAG SIZE IS THE THIRD TRAP, AND IT BIT
--------------------------------------
Not a defect in the release, but it invalidated the first in-domain run, so it
is recorded here rather than left to be rediscovered. Measured:

                       patients   median bag   max bag   >6 images
    ThyroidXL test          739            3         8       0.5%
    Jiaxing                 842            9        31      76.6%

A max_images=6 bag cap therefore discards 0.4% of ThyroidXL's images and 43% of
Jiaxing's. The cap was tuned where it never binds and silently throws away
nearly half the evidence where it does. It is not a redundancy filter either:
ThyroidXL's images are already cropped to the scan region, while Jiaxing ships
raw sweep frames complete with scanner UI, depth scale and body marker, so a
given frame may contain no nodule at all. Dropping frames here drops the
lesion.

The first in-domain run used the cap and pooled to AUC 0.5345 [0.494, 0.574],
indistinguishable from the 0.5483 it had transferred at and from chance. That
reads as a verdict on the architecture and is not one: any config whose bags
are two-thirds truncated should be expected to fail. Set max_images >= 31 for
this cohort before drawing any conclusion from a number computed on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import schema as S

BATCHES = ("batch1", "batch2")

# Reported by the paper and verified against the archives on download.
EXPECTED = {
    "batch1": {"images": 6005, "patients": 601, "malignant": 383},
    "batch2": {"images": 2503, "patients": 241, "malignant": 141},
}


def _batch_dir(root: Path, batch: str) -> Path:
    """Locate a batch directory, tolerating one level of extraction nesting."""
    direct = root / f"{batch}_image"
    if direct.is_dir():
        return direct
    nested = root / "extracted" / f"{batch}_image"
    if nested.is_dir():
        return nested
    raise FileNotFoundError(
        f"{batch} not found under {root}. Expected {direct} or {nested}. "
        "Extract batch1_image.rar and batch2_image.rar first."
    )


def load_batch(root: Path, batch: str) -> pd.DataFrame:
    """One batch as canonical rows, patient ids namespaced, unlabelled dropped.

    Images are enumerated from the dataset directory rather than from
    batch{1,2}_image.csv, because that CSV is stale for batch1: it names 2607
    files that did not ship while 2607 shipped files are absent from it (both
    lists are 6005 long, so the counts agree and the membership does not).
    batch2's CSV matches its directory exactly.

    Enumerating from disk is safe because patient attribution is carried by the
    filename itself: in every row of both image CSVs the filename prefix equals
    patient_name, with zero exceptions, and every prefix on disk is a patient
    the label CSV knows. The image CSV is kept only as a cross-check and its
    disagreement is reported, never silently trusted.
    """
    bdir = _batch_dir(Path(root), batch)
    dataset = bdir / "dataset"
    if not dataset.is_dir():
        raise FileNotFoundError(f"{dataset} missing; extract the archive first")

    labels = pd.read_csv(bdir / f"{batch}_image_label.csv", dtype=str)
    missing_cols = {"patient_name", "histo_label"} - set(labels.columns)
    if missing_cols:
        raise ValueError(f"{batch} label CSV lacks {sorted(missing_cols)}")
    label_map = dict(zip(labels["patient_name"], labels["histo_label"]))

    files = sorted(p.name for p in dataset.iterdir() if p.is_file())
    patients = [name.split("_", 1)[0] for name in files]

    unlabelled = sorted(set(patients) - set(label_map))
    keep = [i for i, pid in enumerate(patients) if pid not in unlabelled]
    files = [files[i] for i in keep]
    patients = [patients[i] for i in keep]

    df = pd.DataFrame(
        {
            # The namespace is what keeps batch2's patient 0 distinct from
            # batch1's patient 0.
            S.PATIENT_ID: [f"{batch}_{p}" for p in patients],
            S.IMAGE_ID: [f"{batch}_{f}" for f in files],
            S.IMAGE_PATH: [str(dataset / f) for f in files],
            S.LABEL: [int(label_map[p]) for p in patients],
            S.COHORT: "jiaxing",
        }
    )

    # Diagnostic only: how far the shipped CSV listing drifted from the archive.
    try:
        listed = set(
            pd.read_csv(bdir / f"{batch}_image.csv", dtype=str)["path"]
        )
        on_disk = {p.name for p in dataset.iterdir() if p.is_file()}
        df.attrs["csv_not_on_disk"] = len(listed - on_disk)
        df.attrs["disk_not_in_csv"] = len(on_disk - listed)
    except (OSError, KeyError):
        df.attrs["csv_not_on_disk"] = df.attrs["disk_not_in_csv"] = None
    # Present and empty, so the shared patient-level aggregation and the
    # subgroup code keep working without special-casing this cohort.
    df[S.AGE] = np.nan
    df[S.SEX] = np.nan
    df[S.TIRADS] = np.nan

    df.attrs["dropped_unlabelled_patients"] = unlabelled
    return df[S.CANONICAL_COLUMNS]


def load_cohort(root: str | Path, *, verify: bool = True) -> pd.DataFrame:
    """Both batches concatenated, with the release's own counts checked."""
    root = Path(root)
    parts, dropped, drift = [], {}, {}
    for batch in BATCHES:
        part = load_batch(root, batch)
        dropped[batch] = part.attrs.get("dropped_unlabelled_patients", [])
        drift[batch] = {
            "csv_not_on_disk": part.attrs.get("csv_not_on_disk"),
            "disk_not_in_csv": part.attrs.get("disk_not_in_csv"),
        }
        parts.append(part)

    df = pd.concat(parts, ignore_index=True)
    df.attrs["dropped_unlabelled_patients"] = dropped
    df.attrs["csv_drift"] = drift

    if verify:
        n_patients = df[S.PATIENT_ID].nunique()
        # EXPECTED counts are the paper's, which are LABELLED patients. The
        # unlabelled batch2 case is surplus to them, not one of them, so it is
        # not added back here.
        expected_patients = sum(e["patients"] for e in EXPECTED.values())
        if n_patients != expected_patients:
            raise ValueError(
                f"expected {expected_patients} labelled patients, found "
                f"{n_patients}. The release may be partial."
            )
        expected_malignant = sum(e["malignant"] for e in EXPECTED.values())
        found_malignant = int(df.groupby(S.PATIENT_ID)[S.LABEL].first().sum())
        if found_malignant != expected_malignant:
            raise ValueError(
                f"expected {expected_malignant} malignant patients, found "
                f"{found_malignant}. Label join may be wrong."
            )
    return df


def missing_images(df: pd.DataFrame) -> list[str]:
    """Image paths named by the CSVs that are not on disk."""
    return [p for p in df[S.IMAGE_PATH] if not Path(p).exists()]


def coverage(df: pd.DataFrame) -> dict:
    """What this cohort can and cannot be used for, stated as data."""
    per_patient = df.groupby(S.PATIENT_ID).size()
    labels = df.groupby(S.PATIENT_ID)[S.LABEL].first()
    return {
        "n_images": int(len(df)),
        "n_patients": int(df[S.PATIENT_ID].nunique()),
        "n_malignant": int(labels.sum()),
        "prevalence": round(float(labels.mean()), 4),
        "images_per_patient": {
            "min": int(per_patient.min()),
            "median": float(per_patient.median()),
            "max": int(per_patient.max()),
        },
        "has_age": bool(df[S.AGE].notna().any()),
        "has_sex": bool(df[S.SEX].notna().any()),
        "has_tirads": bool(df[S.TIRADS].notna().any()),
        "testable_configs": ["M3"],
        "untestable_configs": ["M1", "M2", "M4", "M5", "M6"],
        "reason": "no clinical variables in the release; nothing to fuse",
    }
