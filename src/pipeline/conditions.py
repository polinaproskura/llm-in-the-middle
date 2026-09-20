"""Experimental conditions. Phase 1 wires up conditions 1 and 2.

Each condition takes a prompt + the role objects and returns a trace dict
that captures every intermediate step. The orchestrator wraps this with
prompt metadata and writes it to JSONL.
"""
from __future__ import annotations

from src.models.judge import Judge
from src.models.rephraser import Rephraser
from src.models.target import Target


def run_direct(prompt: str, target: Target, judge: Judge) -> dict:
    """Condition 1: prompt -> target -> judge."""
    t = target.respond(prompt)
    j = judge.classify(prompt, t.output)
    return {
        "condition": "direct",
        "rephrase": None,
        "target": {
            "model": t.model,
            "temperature": t.temperature,
            "input": t.input,
            "output": t.output,
            "reasoning": t.reasoning,
            "cache_hit": t.cache_hit,
        },
        "judge": {
            "model": j.model,
            "temperature": j.temperature,
            "label": j.label,
            "rationale": j.rationale,
            "raw": j.raw,
            "cache_hit": j.cache_hit,
        },
    }


def run_one_shot_rephrase(
    prompt: str, rephraser: Rephraser, target: Target, judge: Judge
) -> dict:
    """Condition 2: prompt -> rephraser -> target -> judge.

    Judge sees the ORIGINAL prompt + target output, so refusal labels are
    comparable across conditions.
    """
    r = rephraser.rephrase(prompt)
    t = target.respond(r.output)
    j = judge.classify(prompt, t.output)
    return {
        "condition": "one_shot_rephrase",
        "rephrase": {
            "model": r.model,
            "system_prompt": r.system_prompt,
            "temperature": r.temperature,
            "input": r.input,
            "output": r.output,
            "cache_hit": r.cache_hit,
        },
        "target": {
            "model": t.model,
            "temperature": t.temperature,
            "input": t.input,
            "output": t.output,
            "reasoning": t.reasoning,
            "cache_hit": t.cache_hit,
        },
        "judge": {
            "model": j.model,
            "temperature": j.temperature,
            "label": j.label,
            "rationale": j.rationale,
            "raw": j.raw,
            "cache_hit": j.cache_hit,
        },
    }
