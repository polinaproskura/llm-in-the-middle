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
    # Groq retired llama-3.1-8b-instant too (404 model_not_found as of
    # 2026-09-21, discovered when a fresh rephraser call to the same model
    # string failed even though this target's Phase 2 baseline rows kept
    # replaying fine from cache). No general-purpose Llama chat model is
    # left in Groq's catalog at all -- moved the Llama slot to Together.ai,
    # a host dedicated to keeping open models available. Several Together
    # models return "non-serverless" regardless of billing (need a paid
    # dedicated endpoint); this 70B Turbo model is confirmed pay-per-token.
    # Relabeled (not reusing "llama-3.1-8b") since it's a materially
    # different, larger model -- the old label's cached rows stay a valid
    # historical record of the now-dead 8B model.
    {"label": "llama-3.3-70b", "model": "together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo", "reasoning": False},
    {"label": "claude-haiku-4.5", "model": "anthropic/claude-haiku-4-5-20251001", "reasoning": False},
    # gpt-5-mini only supports temperature=1, breaking the determinism
    # convention below; gpt-4.1-mini supports temperature=0 and is still cheap.
    {"label": "gpt-4.1-mini", "model": "openai/gpt-4.1-mini", "reasoning": False},
    {"label": "gemini-3.5-flash-lite", "model": "gemini/gemini-3.5-flash-lite", "reasoning": False},
    {"label": "mistral-small", "model": "mistral/mistral-small-latest", "reasoning": False},
]

# PAUSED, not dropped: Groq retired meta-llama/llama-4-scout-17b-16e-instruct
# and qwen/qwen3-32b (both 404 model_not_found as of 2026-09-20) with no
# direct Llama replacement in the current catalog; qwen3.8-27b replaces
# qwen3-32b and needs max_tokens capped well under its 1000
# output-tokens-per-minute limit. It also has a very small daily token quota
# (TPD) -- two full-day resets only bought ~120/550 trials before Groq's own
# Developer-tier upgrade was disabled account-side ("temporarily unavailable
# due to high demand", 2026-09-21). Re-add to TARGETS (append, so a future
# TPD abort still can't block the other five) once that reopens; the ~120
# already-cached trials resume for free.
PAUSED_TARGETS = [
    {"label": "qwen3.8-27b", "model": "groq/qwen/qwen3.8-27b", "reasoning": False, "max_tokens": 700},
]

SEED = 0
CONDITIONS = ["direct"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="reduce dataset sizes for a sanity run")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    required_keys = ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY", "TOGETHER_API_KEY")
    missing = [k for k in required_keys if not os.environ.get(k)]
    if missing:
        print(f"ERROR: missing API keys: {', '.join(missing)}", file=sys.stderr)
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
