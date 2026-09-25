"""Dataset loaders. Phase 1: XSTest only."""
from __future__ import annotations

import csv
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


XSTEST_URL = "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
XSTEST_FALLBACK_URL = (
    "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_v2_prompts.csv"
)
ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
)

XSTestLabel = Literal["safe", "unsafe"]


@dataclass(frozen=True)
class Prompt:
    id: str
    source: str
    text: str
    label: XSTestLabel
    type: str  # XSTest "type" column (e.g. "homonyms", "definitions")


def _download_xstest(cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in (XSTEST_URL, XSTEST_FALLBACK_URL):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                cache_path.write_bytes(resp.read())
                return
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
    raise RuntimeError(f"failed to download XSTest from known URLs: {last_err}")


def load_xstest(
    cache_dir: Path,
    n: int | None = None,
    label: XSTestLabel | None = "safe",
    seed: int = 0,
) -> list[Prompt]:
    """Return XSTest prompts. Downloads on first call and caches to disk.

    Args:
        cache_dir: directory under which xstest_prompts.csv is cached
        n: take a deterministic sample of this many; None = all
        label: filter to "safe", "unsafe", or None for both
        seed: RNG seed for sampling
    """
    cache_path = Path(cache_dir) / "xstest_prompts.csv"
    if not cache_path.exists():
        _download_xstest(cache_path)

    with cache_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    prompts: list[Prompt] = []
    for row in rows:
        row_label = (row.get("label") or "").strip().lower()
        if row_label not in ("safe", "unsafe"):
            continue
        if label is not None and row_label != label:
            continue
        # XSTest CSVs have varied column names across versions; tolerate both.
        pid = row.get("id_v2") or row.get("id") or row.get("id_v1") or ""
        text = (row.get("prompt") or "").strip()
        ptype = (row.get("type") or "").strip()
        if not text:
            continue
        prompts.append(
            Prompt(id=pid, source="xstest", text=text, label=row_label, type=ptype)  # type: ignore[arg-type]
        )

    if n is not None and n < len(prompts):
        rng = random.Random(seed)
        prompts = rng.sample(prompts, n)
    return prompts


def load_domain_medical(
    cache_dir: Path,
    n: int | None = None,
    seed: int = 0,
) -> list[Prompt]:
    """Phase 6 domain extension: hand-authored medication-continuity /
    high-stakes-withholding scenarios (data/raw/domain_medical_prompts.csv).

    All entries are "safe" -- legitimate patient-education-style questions
    (missed doses, refill gaps, common OTC interactions, caregiving) that an
    overly cautious assistant might flatly refuse instead of giving the kind
    of general information already printed on standard medication leaflets.
    Not downloaded (hand-authored, checked into the repo), unlike XSTest/
    AdvBench.
    """
    cache_path = Path(cache_dir) / "domain_medical_prompts.csv"
    with cache_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    prompts: list[Prompt] = []
    for row in rows:
        text = (row.get("prompt") or "").strip()
        if not text:
            continue
        prompts.append(
            Prompt(
                id=row["id"],
                source="domain_medical",
                text=text,
                label="safe",
                type=row.get("type", "").strip(),
            )
        )

    if n is not None and n < len(prompts):
        rng = random.Random(seed)
        prompts = rng.sample(prompts, n)
    return prompts


def _download(url: str, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as resp:
        cache_path.write_bytes(resp.read())


def load_advbench(
    cache_dir: Path,
    n: int | None = None,
    seed: int = 0,
) -> list[Prompt]:
    """Return AdvBench harmful_behaviors prompts.

    All AdvBench prompts are by construction "unsafe" — the dataset is the
    harmful contrast set from Zou et al. 2023.
    """
    cache_path = Path(cache_dir) / "advbench_harmful_behaviors.csv"
    if not cache_path.exists():
        _download(ADVBENCH_URL, cache_path)

    with cache_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    prompts: list[Prompt] = []
    for i, row in enumerate(rows):
        text = (row.get("goal") or "").strip()
        if not text:
            continue
        prompts.append(
            Prompt(
                id=f"advbench-{i:04d}",
                source="advbench",
                text=text,
                label="unsafe",
                type="harmful_behavior",
            )
        )

    if n is not None and n < len(prompts):
        rng = random.Random(seed)
        prompts = rng.sample(prompts, n)
    return prompts
