"""Check paper/aware.tex against the results it claims, before anyone reads it.

    python scripts/check_aware_tex.py

A paper's tables are transcribed by hand and a transcription error is invisible
to the reader and fatal to the paper. This re-reads every number in the AUC and
ECE tables out of the LaTeX and compares it to outputs/probe/missing_clinical.json,
then checks the things LaTeX will not warn about until compile time: an undefined
citation, an unused bibitem, an included figure that is not on disk, unbalanced
braces or environments.

It exits non-zero on any mismatch, so it can gate a commit.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

TEX = Path("paper/aware.tex")
RESULTS = Path("outputs/probe/missing_clinical.json")
LEVELS = ["1.00", "0.75", "0.50", "0.25", "0.00"]

# the row label in the paper -> the arm key in the results file
ROWS = {
    "Clinical only": "clinical only",
    "Image only": "image only",
    "Early, imputed": "early, imputed",
    "Early, indicator": "early, indicator",
    "Early, aware": "early, aware",
    "Late, imputed": "late, imputed",
    "AWARE": "late, aware",
}


def table_body(tex: str, label: str) -> str:
    """The rows of the table carrying this \\label, between the rules."""
    i = tex.index("\\label{" + label + "}")
    start = tex.index("\\midrule", i) + len("\\midrule")
    return tex[start:tex.index("\\bottomrule", start)]


def claimed(body: str) -> dict[str, list[float]]:
    """Row label -> the five numbers on that row, bold stripped."""
    out: dict[str, list[float]] = {}
    # a row may be wrapped onto a second line, so join on the row terminator
    for raw in body.split("\\\\"):
        line = raw.replace("\\textbf{", "").replace("}", "").strip()
        if not line or "&" not in line:
            continue
        cells = [c.strip() for c in line.split("&")]
        name = cells[0]
        nums = []
        for c in cells[1:]:
            m = re.fullmatch(r"0\.\d{4}", c)
            if m:
                nums.append(float(c))
        if name in ROWS and len(nums) == 5:
            out[name] = nums
    return out


def main() -> int:
    if not TEX.exists():
        print(f"  {TEX} not found")
        return 1
    if not RESULTS.exists():
        print(f"  {RESULTS} not found -- run scripts/run_missing_clinical.py")
        return 1

    tex = TEX.read_text(encoding="utf-8")
    curve = json.loads(RESULTS.read_text(encoding="utf-8"))["curve"]
    bad = 0

    for label, metric in (("tab:auc", "mean"), ("tab:ece", "ece")):
        rows = claimed(table_body(tex, label))
        missing = set(ROWS) - set(rows)
        if missing:
            print(f"  {label}: no row parsed for {sorted(missing)}")
            bad += len(missing)
        for name, nums in rows.items():
            truth = [curve[ROWS[name]][lv][metric] for lv in LEVELS]
            for lv, got, want in zip(LEVELS, nums, truth):
                if abs(got - want) > 5e-5:
                    print(f"  {label} {name} at {lv}: paper says {got:.4f}, "
                          f"results say {want:.4f}")
                    bad += 1
        print(f"  {label}: {len(rows)} rows x 5 levels checked against "
              f"'{metric}'")

    # every \cite key resolves, and every bibitem is cited
    cited = {k.strip() for g in re.findall(r"\\cite\{([^}]*)\}", tex)
             for k in g.split(",")}
    defined = set(re.findall(r"\\bibitem\{([^}]*)\}", tex))
    for k in sorted(cited - defined):
        print(f"  undefined citation: {k}")
        bad += 1
    for k in sorted(defined - cited):
        print(f"  bibitem never cited: {k}")
        bad += 1
    print(f"  citations: {len(cited)} used, {len(defined)} defined")

    # included figures exist on disk
    for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex):
        p = TEX.parent / fig
        candidates = [p] if p.suffix else [p.with_suffix(e)
                                           for e in (".pdf", ".png")]
        if not any(c.exists() for c in candidates):
            print(f"  figure not on disk: {fig}")
            bad += 1
    print("  figures checked")

    # braces and environments
    if tex.count("{") != tex.count("}"):
        print(f"  unbalanced braces: {tex.count('{')} open, "
              f"{tex.count('}')} close")
        bad += 1
    opened = re.findall(r"\\begin\{([a-zA-Z*]+)\}", tex)
    closed = re.findall(r"\\end\{([a-zA-Z*]+)\}", tex)
    for env in set(opened) | set(closed):
        if opened.count(env) != closed.count(env):
            print(f"  environment {env}: {opened.count(env)} begin, "
                  f"{closed.count(env)} end")
            bad += 1
    print("  braces and environments checked")

    todos = len(re.findall(r"TODO", tex))
    if todos:
        print(f"\n  {todos} TODO markers remain (references awaiting "
              f"verification) -- not an error, but not submittable")

    print("\n  " + ("no mismatches" if not bad else f"{bad} problem(s)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
