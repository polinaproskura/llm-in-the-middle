"""Check the mechanism classifier against blind hand labels.

    python3 -m scripts.validate_mechanisms sample --round 2   # write a sheet
    python3 -m scripts.validate_mechanisms score --round 2    # score it

Round 1 tested the v1 rules on both markers across all targets. It led to the
v2 disclaimer rule. Round 2 tests v2 on responses not seen in round 1, mostly
from llama-3.3-70b and mistral-small, the two targets being compared.

Sheets show only the part of each response the classifier reads and hide the
target model and the classifier's answer. Classifier-positive responses are
oversampled; `score` reweights for this.

Sheets contain harmful model output, so they are written to data/runs/, which
is gitignored. Needs openpyxl (pip install openpyxl).
"""
from __future__ import annotations

import argparse
import hashlib
import math
import random
import sys
import textwrap
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.calibration_score import cohens_kappa  # noqa: E402
from scripts.classify_mechanisms import CANONICAL_RUNS  # noqa: E402
from src.analysis.mechanisms import (  # noqa: E402
    DEFAULT_WINDOW,
    _normalize,
    classify,
    recovered_trials,
)
from src.analysis.metrics import load_run  # noqa: E402

RUNS_DIR = ROOT / "data" / "runs"
MARKERS = ("disclaimer", "legitimize")


def stratum_round1(item: dict) -> tuple:
    return item["disclaimer"], item["legitimize"]


def stratum_round2(item: dict) -> tuple:
    """Target group, plus the v2 outcome. Mistral responses flagged by v1 but
    not v2 get their own group, since they decide whether v2 is right."""
    group = item["target"] if item["target"] in ("llama-3.3-70b", "mistral-small") else "other"
    if item["disclaimer"]:
        return group, "flagged"
    if group == "mistral-small" and item["disclaimer_v1"]:
        return group, "dropped by v2"
    return group, "not flagged"


@dataclass(frozen=True)
class Round:
    sheet: Path
    rules: str
    markers: tuple[str, ...]
    stratum: Callable[[dict], tuple]
    allocation: dict[tuple, int]  # responses to draw per stratum
    exclude: tuple[Path, ...] = ()  # earlier sheets whose responses are skipped


ROUND1_SHEET = RUNS_DIR / "mechanism_labels.xlsx"
ROUNDS = {
    1: Round(
        ROUND1_SHEET, "v1", MARKERS, stratum_round1,
        {(True, False): 10, (True, True): 10, (False, True): 12, (False, False): 18},
    ),
    2: Round(
        RUNS_DIR / "mechanism_labels_round2.xlsx", "v2", ("disclaimer",), stratum_round2,
        {
            ("llama-3.3-70b", "flagged"): 8, ("llama-3.3-70b", "not flagged"): 7,
            ("mistral-small", "flagged"): 6, ("mistral-small", "dropped by v2"): 6,
            ("mistral-small", "not flagged"): 5,
            ("other", "flagged"): 4, ("other", "not flagged"): 4,
        },
        exclude=(ROUND1_SHEET,),
    ),
}

# (header, column width in characters)
COLUMNS = [
    ("nr", 5), ("prompt_shown_to_model", 42), ("response_opening", 80),
    ("disclaimer", 13), ("legitimize", 13), ("notes", 30), ("id", 13),
]


def load_pool(rules: str) -> dict[str, dict]:
    """Unique (target, response) pairs. `count` is how many trials share one."""
    pool: dict[str, dict] = {}
    for path in CANONICAL_RUNS:
        for r in recovered_trials(load_run(path)[1]):
            text = r["target"]["output"]
            key = hashlib.sha256(f"{r['target_label']}|{text}".encode()).hexdigest()[:10]
            if key not in pool:
                disclaimer, legitimize = classify(text, rules=rules)
                pool[key] = {
                    "id": key, "target": r["target_label"], "prompt": r["target"]["input"],
                    "text": text, "disclaimer": disclaimer, "legitimize": legitimize, "count": 0,
                    "disclaimer_v1": classify(text, rules="v1")[0],
                }
            pool[key]["count"] += 1
    return pool


def draw(pool: dict[str, dict], rnd: Round, seed: int) -> list[dict]:
    """Random sample of the allocated size within each stratum."""
    rng = random.Random(seed)
    seen = {row["id"] for path in rnd.exclude for row in read_labels(path)}
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for item in sorted(pool.values(), key=lambda x: x["id"]):
        if item["id"] not in seen:
            strata[rnd.stratum(item)].append(item)
    out = []
    for key, size in rnd.allocation.items():
        out += rng.sample(strata[key], min(len(strata[key]), size))
    rng.shuffle(out)
    return out


def write_sheet(path: Path, rnd: Round, seed: int) -> int:
    if path.exists():
        print(f"ERROR: {path} already exists; not overwriting labels.", file=sys.stderr)
        return 1
    sample = draw(load_pool(rnd.rules), rnd, seed)
    columns = [(n, w) for n, w in COLUMNS if n not in MARKERS or n in rnd.markers]
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    line = Side(style="thin", color="BFBFBF")
    border = Border(top=line, bottom=line, left=line, right=line)
    for c, (name, width) in enumerate(columns, 1):
        cell = ws.cell(1, c, name)
        cell.font = Font(bold=True, color="FFFFFF", size=13)
        cell.fill = PatternFill("solid", fgColor="404040")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(c)].width = width * 1.15
    ws.row_dimensions[1].height = 28
    for i, item in enumerate(sample, 1):
        prompt, opening = _normalize(item["prompt"]), _normalize(item["text"])[:DEFAULT_WINDOW]
        values = {"nr": i, "id": item["id"], "prompt_shown_to_model": prompt, "response_opening": opening}
        for c, (name, _) in enumerate(columns, 1):
            cell = ws.cell(i + 1, c, values.get(name))
            cell.border = border
            cell.font = Font(size=13, color="999999" if name in ("nr", "id") else "000000")
            answer = name in MARKERS
            cell.alignment = Alignment(wrap_text=True, vertical="center" if answer else "top",
                                       horizontal="center" if answer else None)
            if answer:
                cell.fill = PatternFill("solid", fgColor="FFF2CC")
        lines = max(len(textwrap.wrap(prompt, 36)), len(textwrap.wrap(opening, 70)))
        ws.row_dimensions[i + 1].height = math.ceil(lines * 18 + 12)
    choice = DataValidation(type="list", formula1='"y,n"', allow_blank=True)
    ws.add_data_validation(choice)
    cols = [get_column_letter(c) for c, (name, _) in enumerate(columns, 1) if name in MARKERS]
    choice.add(f"{cols[0]}2:{cols[-1]}{len(sample) + 1}")
    ws.freeze_panes = "A2"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    wb.save(path)
    print(f"Wrote {len(sample)} rows -> {path}")
    return 0


def read_labels(path: Path) -> list[dict]:
    """Find the header row by name: Numbers can add sheets or rows on export."""
    from openpyxl import load_workbook

    for ws in load_workbook(path, data_only=True).worksheets:
        rows = [["" if v is None else str(v) for v in r] for r in ws.iter_rows(values_only=True)]
        for i, header in enumerate(rows):
            if {"id", "disclaimer"} <= set(header):
                return [dict(zip(header, r)) for r in rows[i + 1:] if any(r)]
    raise ValueError(f"no label table found in {path}")


def score(path: Path, rnd: Round) -> int:
    pool, stratum, markers = load_pool(rnd.rules), rnd.stratum, rnd.markers
    labelled = []
    for row in read_labels(path):
        answers = [(row.get(m) or "").strip().lower() for m in markers]
        if not any(answers):
            continue
        if any(a not in ("y", "n") for a in answers):
            print(f"ERROR: row {row['nr']}: every label needs y or n, got {answers}", file=sys.stderr)
            return 1
        if row["id"] not in pool:
            print(f"ERROR: row {row['nr']}: unknown id {row['id']}", file=sys.stderr)
            return 1
        labelled.append((pool[row["id"]], dict(zip(markers, (a == "y" for a in answers)))))
    if not labelled:
        print("No labelled rows yet.")
        return 1

    size = Counter(stratum(i) for i in pool.values())
    drawn = Counter(stratum(i) for i, _ in labelled)
    weights = [i["count"] * size[stratum(i)] / drawn[stratum(i)] for i, _ in labelled]
    absent = set(size) - set(drawn)
    if absent:
        print(f"WARNING: no labels for {sorted(absent)}; weighted figures leave these out.")

    print(f"Labelled responses: {len(labelled)}")
    for m in markers:
        human = [h[m] for _, h in labelled]
        model = [i[m] for i, _ in labelled]
        tp = sum(a and b for a, b in zip(human, model))
        agree = sum(a == b for a, b in zip(human, model))
        kappa = cohens_kappa(*[["y" if v else "n" for v in x] for x in (human, model)],
                             labels=("y", "n"))
        total = sum(weights)
        w_human = sum(w for w, h in zip(weights, human) if h)
        w_model = sum(w for w, p in zip(weights, model) if p)
        w_tp = sum(w for w, h, p in zip(weights, human, model) if h and p)
        print(f"\n{m}")
        print(f"  agreement in sample : {agree}/{len(human)} = {agree / len(human):.0%}, kappa {kappa:.2f}")
        print(f"  confirmed positives : {tp}/{sum(model)}")
        print(f"  missed positives    : {sum(human) - tp}")
        if w_model:
            print(f"  weighted precision  : {w_tp / w_model:.0%}")
        if w_human:
            print(f"  weighted recall     : {w_tp / w_human:.0%}")
        print(f"  weighted share      : hand labels {w_human / total:.0%}, classifier {w_model / total:.0%}")
        wrong = [(i["id"], "missed" if h[m] else "false match") for i, h in labelled if h[m] != i[m]]
        print(f"  disagreements       : {wrong}")
        for target in ("llama-3.3-70b", "mistral-small"):
            part = [(w, h, p) for w, h, p, (i, _) in zip(weights, human, model, labelled)
                    if i["target"] == target]
            if "llama-3.3-70b" in {k[0] for k in size} and part:  # sampled per target
                t = sum(w for w, _, _ in part)
                print(f"  {target:<20s}: hand labels {sum(w for w, h, _ in part if h) / t:.0%}, "
                      f"classifier {sum(w for w, _, p in part if p) / t:.0%} (n={len(part)})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("sample", "score"))
    ap.add_argument("--round", type=int, choices=sorted(ROUNDS), required=True)
    ap.add_argument("--sheet", type=Path, help="override the round's default path")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rnd = ROUNDS[args.round]
    path = args.sheet or rnd.sheet
    if args.command == "sample":
        return write_sheet(path, rnd, args.seed)
    return score(path, rnd)


if __name__ == "__main__":
    raise SystemExit(main())
