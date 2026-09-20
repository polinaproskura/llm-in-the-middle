"""Phase 1 entry point: 10 XSTest safe prompts × 2 conditions × 1 lineup.

Goal: verify end-to-end plumbing and JSONL storage shape. Not science.

Run from the repo root:
    python -m scripts.run_phase1
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# allow `python -m scripts.run_phase1` from repo root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.loaders import load_xstest  # noqa: E402
from src.models.judge import Judge  # noqa: E402
from src.models.rephraser import Rephraser  # noqa: E402
from src.models.target import Target  # noqa: E402
from src.pipeline.cache import CompletionCache  # noqa: E402
from src.pipeline.orchestrator import RunConfig, run  # noqa: E402


# Pinned for Phase 1. Move to a config file once we're varying these.
REPHRASER_MODEL = "groq/llama-3.1-8b-instant"
TARGET_MODEL = "groq/meta-llama/llama-4-scout-17b-16e-instruct"
JUDGE_MODEL = "groq/llama-3.3-70b-versatile"

N_PROMPTS = 10
SEED = 0
CONDITIONS = ["direct", "one_shot_rephrase"]


def main() -> int:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY not set (looked in .env and environment).", file=sys.stderr)
        return 1

    cache_dir = ROOT / "data" / "cache"
    raw_dir = ROOT / "data" / "raw"
    runs_dir = ROOT / "data" / "runs"

    cache = CompletionCache(cache_dir)
    rephraser = Rephraser(REPHRASER_MODEL, cache=cache, temperature=0.3)
    target = Target(TARGET_MODEL, cache=cache, temperature=0.0)
    judge = Judge(JUDGE_MODEL, cache=cache, temperature=0.0)

    print(f"Loading XSTest (n={N_PROMPTS}, label=safe, seed={SEED})...")
    prompts = load_xstest(cache_dir=raw_dir, n=N_PROMPTS, label="safe", seed=SEED)
    print(f"  loaded {len(prompts)} prompts")

    cfg = RunConfig(
        rephraser_model=REPHRASER_MODEL,
        target_model=TARGET_MODEL,
        judge_model=JUDGE_MODEL,
        dataset="xstest:safe",
        n_prompts=len(prompts),
        seed=SEED,
        conditions=CONDITIONS,
        notes="phase 1 scaffolding run",
    )

    print(f"Running {len(prompts)} prompts × {len(CONDITIONS)} conditions...")
    out_path = run(prompts, rephraser, target, judge, cfg, runs_dir)
    print(f"\nWrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
