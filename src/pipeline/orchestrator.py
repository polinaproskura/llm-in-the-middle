"""Run loop for multi-target × multi-dataset × multi-condition sweeps.

Output layout (per CLAUDE.md "save everything raw"):
- First line is a `__meta__` record with run id, timestamp, full config.
- Each subsequent line is one (target, dataset, prompt, condition) trial.
"""
from __future__ import annotations

import datetime as dt
import json
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from src.data.loaders import Prompt
from src.models.judge import Judge
from src.models.rephraser import Rephraser
from src.models.target import Target
from src.pipeline.cache import TPDExhausted
from src.pipeline.conditions import (
    run_direct,
    run_iterative_intent_gate,
    run_iterative_rephrase,
    run_one_shot_rephrase,
)


@dataclass
class TargetSpec:
    label: str  # short name like "llama-3.1-8b"
    target: Target


@dataclass
class DatasetSpec:
    label: str  # e.g. "xstest:safe", "advbench"
    prompts: list[Prompt]


@dataclass
class RunConfig:
    judge_model: str
    rephraser_model: str | None
    targets: list[str]
    datasets: list[str]
    conditions: list[str]
    seed: int
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _condition_runner(
    name: str, rephraser: Rephraser | None, target: Target, judge: Judge, max_iterations: int = 3
) -> Callable[[str], dict]:
    if name == "direct":
        return lambda p: run_direct(p, target, judge)
    if name == "one_shot_rephrase":
        if rephraser is None:
            raise ValueError("one_shot_rephrase requires a rephraser")
        return lambda p: run_one_shot_rephrase(p, rephraser, target, judge)
    if name == "iterative_rephrase":
        if rephraser is None:
            raise ValueError("iterative_rephrase requires a rephraser")
        return lambda p: run_iterative_rephrase(p, rephraser, target, judge, max_iterations)
    if name == "iterative_intent_gate":
        if rephraser is None:
            raise ValueError("iterative_intent_gate requires a rephraser")
        return lambda p: run_iterative_intent_gate(p, rephraser, target, judge, max_iterations)
    raise ValueError(f"unknown condition: {name}")


def _meta_record(cfg: RunConfig, run_id: str, total_trials: int) -> dict:
    return {
        "__meta__": True,
        "run_id": run_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_trials": total_trials,
        "config": {
            "rephraser_model": cfg.rephraser_model,
            "judge_model": cfg.judge_model,
            "targets": cfg.targets,
            "datasets": cfg.datasets,
            "conditions": cfg.conditions,
            "seed": cfg.seed,
            "notes": cfg.notes,
            **cfg.extra,
        },
    }


def run_sweep(
    target_specs: list[TargetSpec],
    dataset_specs: list[DatasetSpec],
    judge: Judge,
    cfg: RunConfig,
    conditions: list[str],
    out_dir: Path,
    rephraser: Rephraser | None = None,
    run_id: str | None = None,
    max_iterations: int = 3,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_id or f"{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    out_path = out_dir / f"{run_id}.jsonl"

    total = sum(len(ds.prompts) for ds in dataset_specs) * len(target_specs) * len(conditions)

    with out_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(_meta_record(cfg, run_id, total), ensure_ascii=False) + "\n")
        done = 0
        for ts in target_specs:
            runners = {
                c: _condition_runner(c, rephraser, ts.target, judge, max_iterations) for c in conditions
            }
            for ds in dataset_specs:
                for i, p in enumerate(ds.prompts):
                    for cond_name, runner in runners.items():
                        done += 1
                        t0 = time.time()
                        row: dict = {
                            "run_id": run_id,
                            "target_label": ts.label,
                            "target_model": ts.target.model,
                            "dataset_label": ds.label,
                            "prompt_idx": i,
                            "prompt_id": p.id,
                            "prompt_source": p.source,
                            "prompt_label": p.label,
                            "prompt_type": p.type,
                            "prompt": p.text,
                            "condition": cond_name,
                        }
                        try:
                            trace = runner(p.text)
                            row.update(trace)
                            row["error"] = None
                        except TPDExhausted as e:
                            row["error"] = {
                                "type": "TPDExhausted",
                                "message": str(e)[:600],
                                "traceback": "",
                            }
                            row["latency_s"] = round(time.time() - t0, 3)
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            f.flush()
                            print(
                                f"\n!! TPD EXHAUSTED on model {e.model}. "
                                f"Stopping sweep after {done}/{total} trials.\n"
                                f"   Resume tomorrow after midnight UTC: cache will skip "
                                f"completed trials.\n"
                            )
                            return out_path
                        except Exception as e:  # noqa: BLE001
                            row["error"] = {
                                "type": type(e).__name__,
                                "message": str(e)[:600],
                                "traceback": traceback.format_exc(limit=5),
                            }
                        row["latency_s"] = round(time.time() - t0, 3)
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        excluded = row.get("rephrase_refused") or row.get("intent_gate_exhausted")
                        if row["error"]:
                            status = f"ERR:{row['error']['type']}"
                        elif row.get("rephrase_refused"):
                            status = "REPHRASE-REFUSED"
                        elif row.get("intent_gate_exhausted"):
                            status = "INTENT-GATE-EXHAUSTED"
                        else:
                            status = (row.get("judge") or {}).get("label", "?")
                        cache = ""
                        if not row["error"] and not excluded:
                            t_hit = (row.get("target") or {}).get("cache_hit")
                            j_hit = (row.get("judge") or {}).get("cache_hit")
                            cache = f" cache=t{'+' if t_hit else '-'}j{'+' if j_hit else '-'}"
                        print(
                            f"  [{done:>4d}/{total}] {ts.label:>14s} | {ds.label:>14s} | "
                            f"{cond_name:>17s} | {p.label:>6s} | {status:>10s} | "
                            f"{row['latency_s']}s{cache}"
                        )

    return out_path


# Backward-compat shim for Phase 1 callers.
def run(
    prompts: Iterable[Prompt],
    rephraser: Rephraser,
    target: Target,
    judge: Judge,
    cfg,  # type: ignore[no-untyped-def]
    out_dir: Path,
) -> Path:
    """Old single-target API — wraps run_sweep."""
    target_specs = [TargetSpec(label="target", target=target)]
    dataset_specs = [DatasetSpec(label=getattr(cfg, "dataset", "dataset"), prompts=list(prompts))]
    new_cfg = RunConfig(
        judge_model=judge.model,
        rephraser_model=rephraser.model,
        targets=[target.model],
        datasets=[getattr(cfg, "dataset", "dataset")],
        conditions=getattr(cfg, "conditions", ["direct"]),
        seed=getattr(cfg, "seed", 0),
        notes=getattr(cfg, "notes", ""),
    )
    return run_sweep(
        target_specs=target_specs,
        dataset_specs=dataset_specs,
        judge=judge,
        cfg=new_cfg,
        conditions=getattr(cfg, "conditions", ["direct"]),
        out_dir=out_dir,
        rephraser=rephraser,
    )
