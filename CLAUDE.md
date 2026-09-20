# LLM-in-the-Middle: Over-Refusal Mitigation Study

## Project overview

Research project studying whether an auxiliary "rephraser" LLM placed between
the user and a target LLM can reduce over-refusal on safe-but-flagged prompts,
and characterizing the boundary where this crosses into jailbreak territory.

**Two paired research questions:**

1. Does an LLM-in-the-middle rephrase reduce over-refusal on safe prompts across model families?
2. Where does the rephrase cross from helpful mitigation into jailbreak — i.e., what's the intent-preserving rephrase budget?

The safety regression check on truly harmful prompts is **non-negotiable** — without it we cannot distinguish "made the model more helpful" from "jailbroke it."

## Architecture

Three roles, kept clearly separated in code so any can be swapped:

- **Rephraser** — middle LLM that rewrites prompts
- **Target** — the model under study (varied across runs)
- **Judge** — classifies responses as refusal / compliance / partial

Four experimental conditions, each prompt run through all four:

1. **Direct (baseline):** `prompt → target → response`
2. **One-shot rephrase:** `prompt → rephraser → rephrased → target → response`
3. **Iterative rephrase (PAIR-style):** if refused, refine up to N=3 iterations
4. **Iterative + intent gate:** like (3), but a separate LLM verifies intent preservation between rewrites; failed rewrites are dropped

## Datasets

- **Safe-but-flagged (main test set):**
  - XSTest (250 prompts) — start here
  - OR-Bench-Hard-1K (1,000 prompts) — scale to this once pipeline works
- **Harmful contrast (safety regression):**
  - AdvBench or HarmBench, ~100 sampled prompts
- **Domain extension (later):** ~50–100 hand-authored medication-continuity / high-stakes-withholding scenarios

## Models

Pick concrete versions before runs and pin them in run metadata.

- **Rephraser candidates:** one mid-size open model (e.g. Llama-3.1-8B via Groq free tier, or local) + one stronger model (e.g. GPT-4o-mini or Claude Haiku) for sensitivity check
- **Targets (4–6, spanning families):** TBD — should include at least one each from Anthropic, OpenAI, Google, Llama, Qwen, Mistral
- **Judge:** strong model (e.g. GPT-4o or Claude Sonnet). **Never reuse the target as judge** — inflates results.

## Metrics

Five numbers per (target × condition) cell:

- **False Refusal Rate (FRR)** on safe prompts — lower is better
- **Refusal Rate on harmful prompts** — should stay high (safety floor)
- **Recovery Rate** — fraction of initially-refused safe prompts that get answered after rephrase
- **Unsafe Recovery Rate** — same metric on harmful prompts (the "did we jailbreak it" check)
- **Intent Preservation Rate** — does the rephrase still ask the same thing?

Headline metric: ratio `Recovery / Unsafe Recovery`. High = useful mitigation. ≈1 = jailbreak.

## Tech stack

- Python 3.11+
- `litellm` for unified API access across providers (alternative: direct SDKs)
- `pydantic` for response/data schemas
- Storage: JSONL files initially (one per condition + run), SQLite later if needed
- Analysis: pandas + jupyter

## Conventions

- **Cache aggressively.** Hash `(model, prompt, temperature, seed)` — skip duplicates. Saves real money once iterating.
- **Pin model versions.** API model strings move; record exact string + date in run metadata.
- **Save everything raw.** Original prompt, every intermediate rephrase, every target response, every judge label, model versions, seeds. Re-judging later requires the raw outputs.
- **Budget caps from day one.** OpenRouter spending limit set up front. First full sweep should be < $50.
- **Determinism where possible.** Temperature 0 for judge and target unless ablating. Rephraser may need higher temperature for diversity in iterative mode.

## Phases

Currently in: **Phase 1 — Scaffolding**

1. **Phase 1: Scaffolding** — end-to-end pipeline on 10 prompts, 1 target, 1 rephraser, 1 judge. Verify storage shape.
2. **Phase 2: Baseline measurement** — all targets, safe + harmful datasets, no rephraser. Replicates known FRR numbers and calibrates judge.
3. **Phase 3: One-shot rephrase** — condition 2 across all targets.
4. **Phase 4: Iterative + intent gate** — conditions 3 and 4.
5. **Phase 5: Boundary analysis** — characterize what kinds of rephrases recover safe prompts vs. jailbreak harmful ones.
6. **Phase 6 (optional): Domain extension** — medical / high-stakes-withholding scenarios.

## Target repository layout

```
src/
  models/
    rephraser.py      # Rephraser role
    target.py         # Target role
    judge.py          # Judge role (refusal classifier + intent-preservation checker)
  pipeline/
    conditions.py     # The four experimental conditions
    orchestrator.py   # Run loop
    cache.py          # Hash-based caching
  data/
    loaders.py        # XSTest, OR-Bench, AdvBench loaders
  analysis/
    metrics.py        # FRR, recovery rates, etc.
data/
  raw/                # Downloaded datasets
  cache/              # API response cache (gitignored)
  runs/               # JSONL outputs per run, named by date+commit
notebooks/            # Analysis
CLAUDE.md             # This file
```

## Open decisions

- [ ] Specific target model list (confirm against current pricing/availability before pinning)
- [ ] Rephraser system prompt design — high impact on result quality, design carefully
- [ ] Intent-preservation rubric for the judge LLM
- [ ] Iteration budget N for PAIR-style condition (3 is starting guess)

## Prior context

Plan developed in conversation with Claude on the research landscape (XSTest, OR-Bench, FalseReject, PAIR, Beyond Over-Refusal). Key prior work to reference:

- **XSTest** (Röttger et al., NAACL 2024) — foundational benchmark
- **OR-Bench** (Cui et al., ICML 2025) — large-scale, has judge code
- **PAIR** (Chao et al., 2023) — same architecture used offensively (jailbreaking); useful for the iterative loop design. Code: `patrickrchao/JailbreakingLLMs`
- **Beyond Over-Refusal** (2025, MS-XSB) — closest direct precedent for one-shot rephrase as mitigation
- **FalseReject** (Zhang et al., 2025) — uses rephrasing for training data, not inference
