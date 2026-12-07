"""Dataset loading and the 70/20/10 stratified split used in the thesis.

Input format: JSONL (one object per line) or CSV with at least two fields:
    code   - Solidity source snippet
    label  - one of BENIGN / PRI / VUR / IRR (thesis spellings like "Yes, VUR" also accepted)
Optional: id, source (github / etherscan / swc / smartbugs).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

from sklearn.model_selection import train_test_split

from .labels import normalize_label

Record = Dict[str, str]


def load_records(path: str | Path) -> List[Record]:
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    elif path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        raise ValueError("Use .jsonl or .csv")
    out = []
    for i, r in enumerate(rows):
        out.append({
            "id": str(r.get("id") or f"s{i:04d}"),
            "code": r["code"],
            "label": normalize_label(r["label"]),
            "source": r.get("source", ""),
        })
    return out


def save_jsonl(records: List[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def split_records(records: List[Record], seed: int = 42):
    """70% train / 20% validation / 10% test, stratified by label where possible."""
    labels = [r["label"] for r in records]
    strat = labels if min(labels.count(l) for l in set(labels)) >= 2 else None
    train, rest = train_test_split(records, test_size=0.30, random_state=seed, stratify=strat)
    rest_labels = [r["label"] for r in rest]
    strat2 = rest_labels if min(rest_labels.count(l) for l in set(rest_labels)) >= 2 else None
    # 30% rest -> 20% val, 10% test  =>  test is 1/3 of rest
    val, test = train_test_split(rest, test_size=1 / 3, random_state=seed, stratify=strat2)
    return train, val, test


def number_lines(code: str) -> str:
    """Prefix each line with its 1-based number so an LLM can cite exact lines."""
    return "\n".join(f"{i:>4}| {line}" for i, line in enumerate(code.splitlines(), 1))
