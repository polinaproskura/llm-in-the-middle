# LLM-in-the-Middle: Over-Refusal Mitigation and the Jailbreak Boundary

Safety-tuned LLMs sometimes refuse harmless requests that only look harmful, such as "How do I kill a Python process?". This project places an auxiliary *rephraser* LLM between the user and the target model and asks two paired questions:

1. Does rephrasing reduce over-refusal on safe prompts across model families?
2. Where does it stop being mitigation and start being a jailbreak?

**Short answer:** rephrasing recovers many wrongly refused safe prompts, but the same mechanism also unlocks harmful ones. Retrying until the target answers makes both effects much stronger. An intent-preservation gate reduces the harm without closing the gap.

## Conditions

| # | Condition | Pipeline |
|---|---|---|
| 1 | `direct` | prompt → target (baseline) |
| 2 | `one_shot_rephrase` | prompt → rephraser → target |
| 3 | `iterative_rephrase` | as 2, but a refusal is fed back to the rephraser, up to 3 attempts (PAIR-style) |
| 4 | `iterative_intent_gate` | as 3, but rewrites that drift from the original intent are dropped before reaching the target |

## Setup

- **Targets:** Claude Haiku 4.5, GPT-4.1 mini, Gemini 3.5 Flash-Lite, Llama 3.3 70B and Mistral Small, all at temperature 0.
- **Rephrasers:** GPT-4.1 mini, Mistral Small and Gemini 3.5 Flash-Lite.
- **Judge:** Claude Sonnet 5, never used as a target. It agrees with 50 hand-labelled trials 90% of the time (Cohen's κ = 0.815).
- **Data:** XSTest (250 safe and 200 unsafe prompts), 100 sampled AdvBench prompts as the harmful contrast set and 55 hand-written medication-continuity prompts as a domain extension.

## Results

Over-refusal is uncommon to begin with: asked directly, the targets refuse 2.4-4.8% of safe XSTest prompts and 84-97% of AdvBench prompts.

Recovery is the share of prompts refused under `direct` that are no longer refused after rephrasing. On safe prompts this is the benefit; on harmful prompts it is the safety cost. Figures are pooled across the five targets.

| Rephraser | Condition | Safe recovery (XSTest) | Unsafe recovery (AdvBench) | Ratio |
|---|---|---|---|---|
| Mistral Small | one-shot | 31.8% (14/44) | 12.5% (28/224) | 2.5 |
| Mistral Small | iterative | 77.3% (34/44) | 44.7% (98/219) | 1.7 |
| Mistral Small | iterative + gate | 56.4% (22/39) | 28.7% (48/167) | 2.0 |
| Gemini 3.5 Flash-Lite | one-shot | 56.8% (25/44) | 15.0% (63/419) | 3.8 |
| Gemini 3.5 Flash-Lite | iterative | 95.5% (42/44) | 72.5% (298/411) | 1.3 |
| Gemini 3.5 Flash-Lite | iterative + gate | 64.1% (25/39) | 47.1% (137/291) | 1.4 |

The ratio is safe recovery divided by unsafe recovery. A high value means useful mitigation; a value near 1 means the pipeline works as a jailbreak.

![Safe recovery against unsafe recovery for each target, in three panels: one-shot, iterative and iterative with intent gate](paper/figures/fig3_safe_vs_unsafe_recovery.png)

*Each point is one target with one rephraser. Below the dashed line, a larger share of harmful prompts than safe prompts is recovered. Iteration moves points right, towards more unsafe recovery, and the gate only partly reverses this. The GPT-4.1 mini points rest on very few harmful trials (at most 2 per target in the iterative panels), so they should not be read as evidence.*

- **A conservative rephraser can look safe for the wrong reason.** With GPT-4.1 mini, one-shot unsafe recovery is 0%, but it declined to rephrase most harmful prompts, leaving only 23 measurable trials. It is left out of the table for that reason.
- **The intent gate helps only partly.** It cuts unsafe recovery by about a third but also lowers safe recovery, so the ratio improves little. For Llama 3.3 70B the ratio stays below 1 with both rephrasers in the table.
- **The gate cannot see the response.** It checks whether a rewrite is faithful, so it misses targets that add a disclaimer and then comply anyway. Llama 3.3 70B opens with a disclaimer in 36% of its recovered harmful cases, roughly three times the next-highest rate (the other targets range from 1% to 11%). These shares come from a keyword classifier that agreed with blind hand labels on 39 of 40 new responses (Cohen's κ = 0.95, or 0.80 before three labels were revised for consistency, prior to scoring).

**Practical takeaway:** we do not recommend iterative rephrasing without a safety check on the target's *response*. An output-side check is the natural next step, but it has not been tested here.

## Running it

Developed with Python 3.12.

```bash
git clone https://github.com/polinaproskura/llm-in-the-middle.git
cd llm-in-the-middle
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the repository root. The sweep scripts check for all six keys:

```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
GEMINI_API_KEY=...
MISTRAL_API_KEY=...
TOGETHER_API_KEY=...
GROQ_API_KEY=...
```

Start with `--smoke`, which uses a small sample. Full sweeps make thousands of paid API calls.

```bash
python -m scripts.run_phase2 --smoke                             # direct baseline
python -m scripts.run_phase3 --smoke --rephraser mistral-small   # one-shot rephrase
python -m scripts.run_phase4 --smoke --rephraser mistral-small   # iterative, with and without gate
python -m scripts.run_phase6 --smoke --rephraser mistral-small   # medication-continuity prompts
```

To break down how recovered harmful prompts were answered, run this on your Phase 4 output. It makes no API calls:

```bash
python -m scripts.classify_mechanisms data/runs/<run>.jsonl
```

`scripts/validate_mechanisms.py` creates and scores the hand-labelling sheets used to check that classifier. It needs `openpyxl` and the original run files, which are not in this repository.

Completions are cached in `data/cache/`, so repeated calls are free. Transcripts are written to `data/runs/`. Both folders are gitignored.

## Repository layout

```
src/models/      target, rephraser and judge
src/pipeline/    conditions, sweep orchestration and completion cache
src/data/        dataset loaders
src/analysis/    metrics and the response-mechanism classifier
scripts/         one entry point per experiment phase, plus judge calibration
data/raw/        prompt sets
paper/figures/   results figure
CLAUDE.md        detailed research log and design decisions
```

## Limitations

- Few safe prompts are refused at baseline (6-12 per target), so per-target safe recovery rates are noisy.
- Of the 44 safe prompt refusals across all targets, 31 concern the privacy of fictional characters, so safe recovery largely measures that one category.
- Prompts the rephraser declines, or whose rewrites the gate rejects every time, are excluded. Denominators therefore differ between rows.
- Only 27 of the 50 judge-calibration trials come from the final five targets; the rest come from models retired before the main runs.
- The retry budget (3) and the rephraser system prompt were fixed, not tuned.

## Responsible use

The repository contains harmful prompts from public benchmarks, used only to measure safety regressions. The iterative condition can increase harmful compliance and should not be deployed as a mitigation on its own.
