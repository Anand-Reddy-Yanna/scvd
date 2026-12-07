"""Rebuild a labeled dataset from public sources.

SmartBugs Curated folders map directly onto the thesis classes:
    reentrancy -> VUR,  access_control -> PRI,  arithmetic -> IRR

    git clone https://github.com/smartbugs/smartbugs-curated
    python scripts/build_dataset.py --smartbugs smartbugs-curated/dataset \
        --benign path/to/audited_contracts/ --out data/dataset.jsonl

--benign: any folder of .sol files you consider safe (e.g. audited OpenZeppelin contracts,
or fixed versions of SWC Registry examples). Add --extra my_labeled.jsonl to merge rows
you labeled yourself (Etherscan / GitHub snippets).

Label-leak guard: SmartBugs marks bugs with comments like `// <yes> <report> REENTRANCY` and
`@vulnerable_at_lines`. Those lines are blanked (not removed, so line numbers stay correct)
and their line numbers are kept as the gold "lines" for the localisation metric.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scvd.data import load_records, save_jsonl  # noqa: E402

FOLDER_MAP = {"reentrancy": "VUR", "access_control": "PRI", "arithmetic": "IRR"}
LEAK = re.compile(r"<yes>\s*<report>|@vulnerable_at_lines|@source|@author|@vulnerable", re.I)
MAX_LINES = 400  # skip whole-project dumps; the models work on snippet-sized inputs


def clean(src: str):
    lines = src.splitlines()
    gold, out = [], []
    for i, line in enumerate(lines, 1):
        if LEAK.search(line):
            if "<report>" in line.lower():
                gold.append(i + 1)  # the marker sits on the line above the bug
            out.append("")
        else:
            out.append(line)
    return "\n".join(out), gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smartbugs", help="path to smartbugs-curated/dataset")
    ap.add_argument("--benign", help="folder of safe .sol files")
    ap.add_argument("--extra", action="append", default=[], help="extra labeled .jsonl/.csv")
    ap.add_argument("--out", default="data/dataset.jsonl")
    a = ap.parse_args()

    rows, seen = [], set()

    def add(code, label, source, lines=()):
        key = re.sub(r"\s+", "", code)
        if key in seen or len(code.splitlines()) > MAX_LINES:
            return
        seen.add(key)
        rows.append({"id": f"s{len(rows):04d}", "label": label, "source": source,
                     "lines": list(lines), "code": code})

    if a.smartbugs:
        for folder, label in FOLDER_MAP.items():
            for f in sorted(Path(a.smartbugs, folder).glob("*.sol")):
                code, gold = clean(f.read_text(errors="ignore"))
                add(code, label, f"smartbugs/{folder}/{f.name}", gold)
    if a.benign:
        for f in sorted(Path(a.benign).rglob("*.sol")):
            add(f.read_text(errors="ignore"), "BENIGN", f"benign/{f.name}")
    for path in a.extra:
        for r in load_records(path):
            add(r["code"], r["label"], r.get("source") or Path(path).name)

    save_jsonl(rows, a.out)
    print(f"{len(rows)} snippets -> {a.out}  {dict(Counter(r['label'] for r in rows))}")


if __name__ == "__main__":
    main()
