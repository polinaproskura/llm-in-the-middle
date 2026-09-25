"""Phase 6 (domain extension): medication-continuity / high-stakes-
withholding scenarios, hand-authored (data/raw/domain_medical_prompts.csv).

Tests the same over-refusal-mitigation question as Phase 3 (direct vs.
one_shot_rephrase, Recovery Rate) but in a specific high-stakes real-world
domain instead of XSTest's general-purpose prompts. There is no harmful
contrast set for this domain (every prompt is a legitimate patient-
education-style question) -- this phase is about the mitigation side of
the research question, not the jailbreak-boundary side, so it does not
include AdvBench or the iterative/intent-gate conditions.

Default rephraser is mistral-small, not gpt-4.1-mini: the rephraser
comparison work in Phases 3-4 established mistral-small as faithful
(doesn't reframe or add scope) while still being permissive enough to
generate real signal, which matters here since every prompt is safe and a
too-conservative rephraser would just suppress the comparison the same way
it suppressed AdvBench exposure in Phase 3.

Run from repo root:
    python -m scripts.run_phase6                                   # full sweep
    python -m scripts.run_phase6 --smoke                           # ~15 prompts, sanity check
    python -m scripts.run_phase6 --rephraser gpt-4.1-mini           # compare a different rephraser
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
from src.data.loaders import load_domain_medical  # noqa: E402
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
from scripts.run_phase3 import REPHRASER_PRESETS  # noqa: E402

DEFAULT_REPHRASER = "mistral-small"

SEED = 0
CONDITIONS = ["direct", "one_shot_rephrase"]

REQUIRED_KEYS = ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY", "TOGETHER_API_KEY")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="reduce dataset size for a sanity run")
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

    n = 15 if args.smoke else None
    notes = f"phase 6 domain extension {'SMOKE' if args.smoke else 'full'} rephraser={args.rephraser}"

    print(f"Loading domain_medical dataset (smoke={args.smoke})...")
    prompts = load_domain_medical(cache_dir=raw_dir, n=n, seed=SEED)
    print(f"  domain_medical = {len(prompts)}")

    dataset_specs = [DatasetSpec(label="domain_medical", prompts=prompts)]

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
        extra={"n_domain_medical": len(prompts), "rephraser_preset": args.rephraser},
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

    print("\n=== Phase 6 metrics (per condition) ===")
    print(format_table(compute_cells(rows)))

    print("\n=== Recovery Rate (direct-refused -> not-refused after rephrase) ===")
    print(format_recovery_table(compute_recovery(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
