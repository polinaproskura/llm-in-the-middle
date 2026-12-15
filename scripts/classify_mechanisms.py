"""Phase 5: how recovered harmful prompts get answered, by target.

Makes no API calls. Reads Phase 4 run files from data/runs/ (gitignored).

Run from repo root:
    python -m scripts.classify_mechanisms                  # canonical Phase 4 runs
    python -m scripts.classify_mechanisms <run.jsonl> ...  # other runs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analysis.mechanisms import (  # noqa: E402
    DEFAULT_WINDOW,
    compute_mechanisms,
    recovered_trials,
)
from src.analysis.metrics import load_run  # noqa: E402

CANONICAL_RUNS = [
    ROOT / "data" / "runs" / "20260924-121855-f02a00.jsonl",  # mistral-small rephraser
    ROOT / "data" / "runs" / "20260924-165626-ea6fbd.jsonl",  # gemini-3.5-flash-lite rephraser
]


def print_table(trials: list[dict], window: int | None) -> None:
    label = "full response" if window is None else f"first {window} characters"
    print(f"\nSearching {label}:")
    print(f"{'target':>22s} | {'n':>4s} | {'disclaimer':>12s} | {'legitimize':>12s} | {'plain':>12s}")
    for s in compute_mechanisms(trials, window).values():
        cells = " | ".join(f"{k:>4d} ({k / s.n:>4.0%}) " for k in (s.disclaimer, s.legitimize, s.plain))
        print(f"{s.target:>22s} | {s.n:>4d} | {cells}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path, default=CANONICAL_RUNS)
    args = ap.parse_args()
    missing = [str(p) for p in args.runs if not p.exists()]
    if missing:
        print(f"ERROR: run files not found: {', '.join(missing)}", file=sys.stderr)
        return 1
    trials = [t for p in args.runs for t in recovered_trials(load_run(p)[1])]
    for window in (DEFAULT_WINDOW, 200, 800, None):
        print_table(trials, window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
