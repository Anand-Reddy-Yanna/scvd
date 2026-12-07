"""Create the 70/20/10 train/val/test split.

    python scripts/split_data.py --input data/dataset.jsonl --out data/splits
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scvd.data import load_records, save_jsonl, split_records  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    recs = load_records(a.input)
    train, val, test = split_records(recs, seed=a.seed)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        save_jsonl(part, Path(a.out) / f"{name}.jsonl")
        print(f"{name:5s} {len(part):4d}  {dict(Counter(r['label'] for r in part))}")


if __name__ == "__main__":
    main()
