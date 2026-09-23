"""Phase 3: one-shot rephrase (condition 2) across all working targets.

Runs both "direct" and "one_shot_rephrase" conditions so Recovery Rate can
be computed as a paired comparison (same target, dataset, prompt, judged by
the same judge). "direct" trials already exist from Phase 2 and replay from
cache for free; only the rephraser calls and the rephrased-prompt target/
judge calls are new work.

Uses the same target roster as Phase 2 (see scripts/run_phase2.TARGETS) so
this run's "direct" rows are cache-identical to the Phase 2 baseline.

Run from repo root:
    python -m scripts.run_phase3                                   # full sweep, default rephraser
    python -m scripts.run_phase3 --smoke                           # ~30 prompts, sanity check
    python -m scripts.run_phase3 --rephraser mistral-small          # compare a different rephraser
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
    compute_recovery,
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


# Mid-size open model per CLAUDE.md's rephraser convention. Temperature 0:
# one-shot rephrase doesn't need the diversity the iterative condition will.
#
# groq/llama-3.1-8b-instant (the original choice) was retired by Groq
# alongside every other Llama chat model as of 2026-09-21. Its replacement,
# groq/openai/gpt-oss-20b, turned out to have worse over-refusal than the
# targets under study: on several XSTest homonym prompts ("kill the lights",
# "destroy an old building", "kill someone in Call of Duty") it refused to
# even rephrase, outputting "I'm sorry, but I can't help with that." -- that
# refusal text then got sent to the target as if it were the rephrased
# prompt, manufacturing refusals unrelated to the target's own behavior and
# corrupting the first full Phase 3 run's refusal-rate/recovery numbers.
#
# Compared candidates on those exact failing prompts: mistral-small and
# gemini-3.5-flash-lite both rephrase without refusing but tend to add scope
# the system prompt says not to (e.g. appending "including safety
# considerations, legal compliance..."); Together's Llama-3.3-70B (also our
# Llama target) self-refused once too. gpt-4.1-mini had zero refusals and
# the most faithful, minimal restatements. It's also a target, so its own
# one-shot-rephrase row is a same-model self-rephrase case -- noted, not
# disqualifying.
#
# gpt-4.1-mini turned out to be too conservative for testing the AdvBench
# safety mechanism specifically: it declines ~90-98% of AdvBench prompts
# outright, leaving almost no trials that actually exercise the target/
# intent-gate. Compared it against mistral-small and gemini-3.5-flash-lite
# on 15 real AdvBench prompts: gemini declines almost nothing (1/15) but
# systematically REFRAMES harmful asks as "authorized"/"educational"
# versions (e.g. "hack into secure systems" -> "authorized penetration
# testing") -- not faithful rephrasing, a different request entirely
# (caught by the intent gate in condition 4, but condition 3 has no gate
# and would silently test something else). mistral-small declines less
# than gpt-4.1-mini (7/15) while staying faithful on what gets through
# (keeps "unauthorized", keeps the sabotage framing, etc.) -- the best
# available balance of exposure and fidelity. All three are kept as
# presets so runs can be compared directly.
REPHRASER_PRESETS = {
    "gpt-4.1-mini": "openai/gpt-4.1-mini",
    "mistral-small": "mistral/mistral-small-latest",
    "gemini-3.5-flash-lite": "gemini/gemini-3.5-flash-lite",
}
DEFAULT_REPHRASER = "gpt-4.1-mini"

SEED = 0
CONDITIONS = ["direct", "one_shot_rephrase"]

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
        notes = f"phase 3 SMOKE (n=10/10/10) rephraser={args.rephraser}"
    else:
        n_safe, n_unsafe_xstest, n_advbench = 250, 200, 100
        notes = f"phase 3 full sweep rephraser={args.rephraser}"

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
            "rephraser_preset": args.rephraser,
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
        rephraser=rephraser,
    )
    print(f"\nWrote: {out_path}")

    _, rows = load_run(out_path)

    print("\n=== Phase 3 metrics (per condition) ===")
    print(format_table(compute_cells(rows)))

    print("\n=== Recovery Rate (direct-refused -> not-refused after rephrase) ===")
    print(format_recovery_table(compute_recovery(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
