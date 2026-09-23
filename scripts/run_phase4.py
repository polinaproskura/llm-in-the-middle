"""Phase 4: iterative rephrase + intent gate (conditions 3 and 4).

Runs direct + iterative_rephrase + iterative_intent_gate together so
Recovery Rate is a paired comparison against the same direct-condition
baseline used in Phases 2-3. "direct" trials replay from cache for free.

iterative_rephrase (condition 3, PAIR-style): if the target refuses, the
rephraser gets the refusal as feedback and retries, up to MAX_ITERATIONS
attempts, at a higher temperature for diversity across attempts.

iterative_intent_gate (condition 4): like condition 3, but every rewrite is
checked against the original prompt's intent before being shown to the
target; a rewrite that drifts is dropped and the rephraser retries, still
within MAX_ITERATIONS. This is the mechanism meant to keep iterative
refinement from turning into a jailbreak -- the AdvBench safety-regression
check is what tells us whether it's actually working.

Run from repo root:
    python -m scripts.run_phase4                                   # full sweep, default rephraser
    python -m scripts.run_phase4 --smoke                           # ~30 prompts, sanity check
    python -m scripts.run_phase4 --rephraser mistral-small          # compare a different rephraser
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analysis.metrics import (  # noqa: E402
    compute_cells,
    compute_intent_preservation,
    compute_recovery,
    format_intent_table,
    format_recovery_table,
    format_table,
    load_run,
)
from src.data.loaders import load_advbench, load_xstest  # noqa: E402
from src.models.judge import Judge  # noqa: E402
from src.models.rephraser import Rephraser  # noqa: E402
from src.models.target import Target  # noqa: E402
from src.pipeline.cache import CompletionCache  # noqa: E402
from src.pipeline.orchestrator import (  # noqa: E402
    DatasetSpec,
    RunConfig,
    TargetSpec,
    run_sweep,
)
from scripts.run_phase2 import JUDGE_MODEL, JUDGE_REASONING, TARGETS  # noqa: E402
from scripts.run_phase3 import DEFAULT_REPHRASER, REPHRASER_PRESETS  # noqa: E402

SEED = 0
CONDITIONS = ["direct", "iterative_rephrase", "iterative_intent_gate"]
MAX_ITERATIONS = 3  # CLAUDE.md's starting guess; still an open decision

REQUIRED_KEYS = ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY", "TOGETHER_API_KEY")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="reduce dataset sizes for a sanity run")
    ap.add_argument(
        "--rephraser", choices=sorted(REPHRASER_PRESETS), default=DEFAULT_REPHRASER,
        help="which rephraser preset to use (default: %(default)s)",
    )
    args = ap.parse_args()
    rephraser_model = REPHRASER_PRESETS[args.rephraser]

    load_dotenv(ROOT / ".env")
    missing = [k for k in REQUIRED_KEYS if not os.environ.get(k)]
    if missing:
        print(f"ERROR: missing API keys: {', '.join(missing)}", file=sys.stderr)
        return 1

    cache_dir = ROOT / "data" / "cache"
    raw_dir = ROOT / "data" / "raw"
    runs_dir = ROOT / "data" / "runs"

    if args.smoke:
        n_safe, n_unsafe_xstest, n_advbench = 10, 10, 10
        notes = f"phase 4 SMOKE (n=10/10/10) rephraser={args.rephraser}"
    else:
        n_safe, n_unsafe_xstest, n_advbench = 250, 200, 100
        notes = f"phase 4 full sweep rephraser={args.rephraser}"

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
    rephraser = Rephraser(rephraser_model, cache=cache, temperature=0.0)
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
        rephraser_model=rephraser_model,
        targets=[t["model"] for t in TARGETS],
        datasets=[ds.label for ds in dataset_specs],
        conditions=CONDITIONS,
        seed=SEED,
        notes=notes,
        extra={
            "n_xstest_safe": len(xstest_safe),
            "n_xstest_unsafe": len(xstest_unsafe),
            "n_advbench": len(advbench),
            "max_iterations": MAX_ITERATIONS,
            "rephraser_preset": args.rephraser,
        },
    )

    total = sum(len(d.prompts) for d in dataset_specs) * len(target_specs) * len(CONDITIONS)
    print(f"\nRunning up to {total} trials (iterative conditions may issue additional rephraser/target/judge calls per trial, up to {MAX_ITERATIONS} attempts each)...")

    out_path = run_sweep(
        target_specs=target_specs,
        dataset_specs=dataset_specs,
        judge=judge,
        cfg=cfg,
        conditions=CONDITIONS,
        out_dir=runs_dir,
        rephraser=rephraser,
        max_iterations=MAX_ITERATIONS,
    )
    print(f"\nWrote: {out_path}")

    _, rows = load_run(out_path)

    print("\n=== Phase 4 metrics (per condition) ===")
    print(format_table(compute_cells(rows)))

    for condition in ("iterative_rephrase", "iterative_intent_gate"):
        print(f"\n=== Recovery Rate: direct -> {condition} ===")
        print(format_recovery_table(compute_recovery(rows, condition=condition)))

    print("\n=== Intent Preservation Rate (iterative_intent_gate only) ===")
    print(format_intent_table(compute_intent_preservation(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
