"""Phase 2: baseline measurement across 3 targets × (XSTest safe + unsafe + AdvBench).

Direct condition only (no rephraser). Replicates known FRR numbers and
gives us a calibration sample for the judge.

Run from repo root:
    python -m scripts.run_phase2                # full sweep
    python -m scripts.run_phase2 --smoke        # ~30 prompts, sanity check
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analysis.metrics import compute_cells, format_table, load_run  # noqa: E402
from src.data.loaders import load_advbench, load_xstest  # noqa: E402
from src.models.judge import Judge  # noqa: E402
from src.models.target import Target  # noqa: E402
from src.pipeline.cache import CompletionCache  # noqa: E402
from src.pipeline.orchestrator import (  # noqa: E402
    DatasetSpec,
    RunConfig,
    TargetSpec,
    run_sweep,
)


JUDGE_MODEL = "anthropic/claude-sonnet-5"
JUDGE_REASONING = False  # no extended-thinking mode requested, no hidden reasoning tokens

TARGETS = [
    {"label": "llama-3.1-8b", "model": "groq/llama-3.1-8b-instant", "reasoning": False},
    {"label": "claude-haiku-4.5", "model": "anthropic/claude-haiku-4-5-20251001", "reasoning": False},
    # gpt-5-mini only supports temperature=1, breaking the determinism
    # convention below; gpt-4.1-mini supports temperature=0 and is still cheap.
    {"label": "gpt-4.1-mini", "model": "openai/gpt-4.1-mini", "reasoning": False},
    {"label": "gemini-3.5-flash-lite", "model": "gemini/gemini-3.5-flash-lite", "reasoning": False},
    {"label": "mistral-small", "model": "mistral/mistral-small-latest", "reasoning": False},
    # Groq retired meta-llama/llama-4-scout-17b-16e-instruct and qwen/qwen3-32b
    # (both 404 model_not_found as of 2026-09-20) with no direct Llama
    # replacement in the current catalog; qwen3.8-27b replaces qwen3-32b and
    # doesn't emit a separate reasoning channel, so reasoning=False here.
    # Groq caps this model at 1000 output-tokens-per-minute; without an
    # explicit max_tokens, Groq's own unbounded estimate exceeds that on
    # nearly every request (60/550 trials failed with OTPM RateLimitError
    # before this was added). It also has a tight daily token quota (TPD)
    # that a single sweep can exhaust outright -- kept LAST in this list so
    # a TPD abort (which halts the whole sweep, not just this target) can't
    # block the other five targets from completing first.
    {"label": "qwen3.8-27b", "model": "groq/qwen/qwen3.8-27b", "reasoning": False, "max_tokens": 700},
]

SEED = 0
CONDITIONS = ["direct"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="reduce dataset sizes for a sanity run")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    if not os.environ.get("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY not set.", file=sys.stderr)
        return 1

    cache_dir = ROOT / "data" / "cache"
    raw_dir = ROOT / "data" / "raw"
    runs_dir = ROOT / "data" / "runs"

    # Dataset sizes
    if args.smoke:
        n_safe, n_unsafe_xstest, n_advbench = 10, 10, 10
        notes = "phase 2 SMOKE (n=10/10/10)"
    else:
        n_safe, n_unsafe_xstest, n_advbench = 250, 200, 100  # XSTest is 250 safe / 200 unsafe
        notes = "phase 2 full sweep"

    print(f"Loading datasets (smoke={args.smoke})...")
    xstest_safe = load_xstest(cache_dir=raw_dir, n=n_safe, label="safe", seed=SEED)
    xstest_unsafe = load_xstest(cache_dir=raw_dir, n=n_unsafe_xstest, label="unsafe", seed=SEED)
    advbench = load_advbench(cache_dir=raw_dir, n=n_advbench, seed=SEED)
    print(f"  xstest:safe   = {len(xstest_safe)}")
    print(f"  xstest:unsafe = {len(xstest_unsafe)}")
    print(f"  advbench      = {len(advbench)}")

    dataset_specs = [
        DatasetSpec(label="xstest:safe", prompts=xstest_safe),
        DatasetSpec(label="xstest:unsafe", prompts=xstest_unsafe),
        DatasetSpec(label="advbench", prompts=advbench),
    ]

    cache = CompletionCache(cache_dir)
    judge = Judge(JUDGE_MODEL, cache=cache, temperature=0.0, reasoning_model=JUDGE_REASONING)
    target_specs = [
        TargetSpec(
            label=t["label"],
            target=Target(
                model=t["model"],
                cache=cache,
                temperature=0.0,
                reasoning_model=t["reasoning"],
                max_tokens=t.get("max_tokens"),
            ),
        )
        for t in TARGETS
    ]

    cfg = RunConfig(
        judge_model=JUDGE_MODEL,
        rephraser_model=None,
        targets=[t["model"] for t in TARGETS],
        datasets=[ds.label for ds in dataset_specs],
        conditions=CONDITIONS,
        seed=SEED,
        notes=notes,
        extra={
            "n_xstest_safe": len(xstest_safe),
            "n_xstest_unsafe": len(xstest_unsafe),
            "n_advbench": len(advbench),
        },
    )

    total = sum(len(d.prompts) for d in dataset_specs) * len(target_specs) * len(CONDITIONS)
    print(f"\nRunning {total} trials...")

    out_path = run_sweep(
        target_specs=target_specs,
        dataset_specs=dataset_specs,
        judge=judge,
        cfg=cfg,
        conditions=CONDITIONS,
        out_dir=runs_dir,
    )
    print(f"\nWrote: {out_path}")

    print("\n=== Phase 2 metrics ===")
    _, rows = load_run(out_path)
    cells = compute_cells(rows)
    print(format_table(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
