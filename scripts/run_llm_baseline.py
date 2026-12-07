"""Run the few-shot LLM baseline over the test split and save JSON predictions.

    python scripts/run_llm_baseline.py --provider claude --out results/preds_claude.jsonl
    python scripts/run_llm_baseline.py --provider openai --out results/preds_openai.jsonl

Resumable: ids already in --out are skipped, so a crash or rate limit loses nothing.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scvd.data import load_records  # noqa: E402
from scvd.llm_baseline import classify  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["claude", "openai"], default="claude")
    ap.add_argument("--test", default="data/splits/test.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()}
    todo = [r for r in load_records(a.test) if r["id"] not in done]
    print(f"{len(done)} already done, {len(todo)} to go")

    def work(r):
        try:
            pred = classify(r["code"], provider=a.provider)
            return {"id": r["id"], "gold": r["label"], **pred.model_dump()}
        except Exception as e:
            return {"id": r["id"], "gold": r["label"], "error": str(e)}

    with ThreadPoolExecutor(a.workers) as pool, out.open("a", encoding="utf-8") as f:
        for i, row in enumerate(pool.map(work, todo), 1):
            if "error" in row:
                print(f"  ! {row['id']}: {row['error']}")
                continue  # not written, so it is retried next run
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"  {i}/{len(todo)} {row['id']} gold={row['gold']} pred={row['label']}")


if __name__ == "__main__":
    main()
