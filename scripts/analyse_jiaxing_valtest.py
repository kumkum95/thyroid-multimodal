"""Is the val-test gap on Jiaxing real signal, or epoch-selection noise?

Across both in-domain runs every fold peaked at val AUC 0.55-0.70 and then
tested at roughly chance. Two readings:

  (a) the model learns something that does not reach the test fold -- which
      makes no sense, since val patients are held out from training too and
      the two splits are drawn from the same 842 patients;
  (b) the reported val AUC is max-over-epochs on 101 patients, and selecting
      the maximum of a noisy sequence inflates it. Under (b) the test AUC is
      the honest estimate and the val peak is an artefact.

(b) predicts two things this script checks: best-val should not correlate with
test across folds, and the inflation should match the size expected from the
Hanley-McNeil standard error for n=101 at this prevalence.
"""

import json
import re
import sys
from pathlib import Path


def parse_log(path: Path):
    """Return [(fold, [val AUCs by epoch])] from a Kaggle kernel log."""
    folds, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip().lstrip(",")
        try:
            text = json.loads(s).get("data", "")
        except Exception:
            continue
        if m := re.search(r"--- fold (\d+):", text):
            cur = []
            folds.append((int(m.group(1)), cur))
        elif (m := re.search(r"val AUC ([0-9.]+)", text)) and cur is not None:
            cur.append(float(m.group(1)))
    return folds


def hanley_se(auc: float, n_pos: int, n_neg: int) -> float:
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2)
           + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return var**0.5


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = (sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) ** 0.5
    return num / den if den else float("nan")


def main() -> None:
    bv, tv = [], []
    for label, log, res in [  # usage: <cap6 log> <cap6 json> <uncapped log> <uncapped json>
        ("capped  (max_images 6)", sys.argv[1], sys.argv[2]),
        ("uncapped(max_images 32)", sys.argv[3], sys.argv[4]),
    ]:
        folds = parse_log(Path(log))
        summary = json.loads(Path(res).read_text())
        print(f"\n{label}   pooled OOF {summary['oof']['auc']:.4f} "
              f"[{summary['oof']['auc_lo']:.4f}, {summary['oof']['auc_hi']:.4f}]")
        print("  fold  epochs  best val   test    gap")
        for (f, vals), row in zip(folds, summary["folds"]):
            best = max(vals)
            print(f"   {f}     {len(vals):>3}     {best:.4f}   {row['auc']:.4f}  "
                  f"{best - row['auc']:+.4f}")
            bv.append(best)
            tv.append(row["auc"])

    n = len(bv)
    print(f"\nacross all {n} folds")
    print(f"  mean best val  {sum(bv)/n:.4f}")
    print(f"  mean test      {sum(tv)/n:.4f}")
    print(f"  mean gap       {sum(bv)/n - sum(tv)/n:+.4f}")
    print(f"  corr(best val, test)  r = {pearson(bv, tv):+.3f}")

    # Expected inflation from selecting the max of k roughly independent draws.
    # Validation folds are ~101 patients at the cohort's 62.2% prevalence.
    se = hanley_se(0.50, 63, 38)
    print(f"\n  Hanley-McNeil SE at AUC 0.50, n=101 (63 pos / 38 neg): {se:.4f}")
    for k in (10, 16, 20):
        # E[max of k standard normals], Blom's approximation.
        import math
        e_max = (math.sqrt(2 * math.log(k))
                 - (math.log(math.log(k)) + math.log(4 * math.pi))
                 / (2 * math.sqrt(2 * math.log(k))))
        print(f"  max over {k:>2} epochs of a TRUE 0.50 model: "
              f"E[val] = {0.50 + e_max * se:.4f}")


if __name__ == "__main__":
    main()
