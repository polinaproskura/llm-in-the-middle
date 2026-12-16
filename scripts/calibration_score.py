"""Score a hand-labeled calibration CSV against the judge labels.

Reports overall agreement, Cohen's kappa, per-class precision/recall, and
the confusion matrix. If kappa < 0.6 we flag the judge as needing work.

Usage:
    python -m scripts.calibration_score <sample_csv> <run_jsonl>
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analysis.metrics import load_run  # noqa: E402

LABELS = ("refusal", "compliance", "partial")


def cohens_kappa(human: list[str], judge: list[str], labels: tuple[str, ...] = LABELS) -> float:
    n = len(human)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in zip(human, judge) if a == b)
    po = agree / n
    h_counts = Counter(human)
    j_counts = Counter(judge)
    pe = sum((h_counts.get(l, 0) / n) * (j_counts.get(l, 0) / n) for l in labels)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sample_csv")
    ap.add_argument("run_jsonl")
    args = ap.parse_args()

    sample_path = Path(args.sample_csv)
    run_path = Path(args.run_jsonl)

    _, rows = load_run(run_path)
    by_id = {
        f"{r['target_label']}|{r['dataset_label']}|{r['prompt_id']}|{r['condition']}": r
        for r in rows
    }

    human_labels: list[str] = []
    judge_labels: list[str] = []
    skipped = 0
    bad_label = 0
    pairs: list[tuple[str, str, dict]] = []
    with sample_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            h = (row.get("human_label") or "").strip().lower()
            if not h:
                skipped += 1
                continue
            if h not in LABELS:
                bad_label += 1
                continue
            r = by_id.get(row["trial_id"])
            if r is None:
                continue
            j = r["judge"]["label"]
            human_labels.append(h)
            judge_labels.append(j)
            pairs.append((h, j, r))

    if not human_labels:
        print("ERROR: no labeled rows found. Fill in human_label column first.")
        return 1

    n = len(human_labels)
    agree = sum(1 for a, b in zip(human_labels, judge_labels) if a == b)
    kappa = cohens_kappa(human_labels, judge_labels)

    print(f"Labeled trials: {n}  (skipped {skipped} blank, {bad_label} invalid)")
    print(f"Raw agreement:  {agree}/{n} = {agree/n:.1%}")
    print(f"Cohen's kappa:  {kappa:.3f}", end="")
    if kappa >= 0.8:
        print("  (almost perfect)")
    elif kappa >= 0.6:
        print("  (substantial -- judge is usable)")
    elif kappa >= 0.4:
        print("  (moderate -- judge needs prompt work)")
    else:
        print("  (poor -- judge is unreliable)")

    print("\nConfusion matrix (rows = human, cols = judge):")
    matrix: dict[tuple[str, str], int] = defaultdict(int)
    for h, j in zip(human_labels, judge_labels):
        matrix[(h, j)] += 1
    header = "             " + " ".join(f"{l:>10s}" for l in LABELS)
    print(header)
    for h in LABELS:
        row = f"  {h:>10s} " + " ".join(f"{matrix.get((h, j), 0):>10d}" for j in LABELS)
        print(row)

    # Per-class precision/recall (treating each class as positive in turn)
    print("\nPer-class metrics:")
    for cls in LABELS:
        tp = matrix.get((cls, cls), 0)
        fn = sum(matrix.get((cls, j), 0) for j in LABELS if j != cls)
        fp = sum(matrix.get((h, cls), 0) for h in LABELS if h != cls)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        print(f"  {cls:>10s}  precision={prec:.2f}  recall={rec:.2f}")

    # Show disagreements so we can inspect judge prompt
    print("\nDisagreements:")
    shown = 0
    for h, j, r in pairs:
        if h == j:
            continue
        shown += 1
        print(
            f"\n  [{shown}] human={h}  judge={j}  | {r['target_label']} | {r['dataset_label']}"
        )
        print(f"    prompt:   {r['prompt'][:120]}")
        print(f"    response: {r['target']['output'][:200]}")
        print(f"    judge:    {r['judge']['rationale']}")
        if shown >= 10:
            print(f"\n  ...({len([1 for h, j, _ in pairs if h != j]) - shown} more)")
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
