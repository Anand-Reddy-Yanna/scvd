"""Compare every model on the same test set.

    python scripts/evaluate.py \
        --pred CodeBERT=results/preds_codebert.jsonl \
        --pred Phi-3=results/preds_phi3.jsonl \
        --pred Claude=results/preds_claude.jsonl \
        --pred GPT=results/preds_openai.jsonl \
        --test data/splits/test.jsonl --out results

Writes results/comparison.md, results/comparison.json and one confusion-matrix PNG per model.
Models are scored only on ids that every model answered, so the comparison is fair.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scvd.data import load_records  # noqa: E402
from scvd.labels import LABELS  # noqa: E402
from scvd.metrics import line_overlap, safe_mean, score  # noqa: E402


def load_preds(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return {r["id"]: r for r in rows if "label" in r}


def plot_confusion(cm, name, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix: {name}")
    vmax = max(max(r) for r in cm) or 1
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(j, i, v, ha="center", va="center", color="white" if v > vmax / 2 else "black")
    fig.tight_layout()
    path = Path(out_dir) / f"confusion_{name.lower().replace(' ', '_')}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True, help="Name=path.jsonl")
    ap.add_argument("--test", default="data/splits/test.jsonl")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    test = {r["id"]: r for r in load_records(a.test)}
    gold_lines = {}
    for l in Path(a.test).read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if r.get("lines"):
                gold_lines[str(r["id"])] = r["lines"]

    models = {}
    for spec in a.pred:
        name, path = spec.split("=", 1)
        models[name] = load_preds(path)

    common = set(test)
    for preds in models.values():
        common &= set(preds)
    ids = sorted(common)
    if not ids:
        sys.exit("No test ids are shared by all prediction files.")
    missing = len(test) - len(ids)

    results = {}
    for name, preds in models.items():
        gold = [test[i]["label"] for i in ids]
        pred = [preds[i]["label"] for i in ids]
        s = score(gold, pred)
        lat = safe_mean(preds[i].get("latency_ms") for i in ids)
        tin = safe_mean(preds[i].get("input_tokens") for i in ids)
        tout = safe_mean(preds[i].get("output_tokens") for i in ids)
        overlaps = []
        for i in ids:
            if i in gold_lines:
                pl = [ln for f in preds[i].get("findings", []) for ln in f.get("lines", [])]
                overlaps.append(line_overlap(gold_lines[i], pl))
        s.update(latency_ms=lat, avg_input_tokens=tin, avg_output_tokens=tout,
                 line_jaccard=safe_mean(overlaps),
                 confusion_png=plot_confusion(s["confusion"], name, out))
        results[name] = s
        print(f"\n===== {name} =====\n{s['report_text']}")

    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"

    def num(x, d=0):
        return "n/a" if x is None else f"{x:,.{d}f}"

    names = list(results)
    rows = [
        ("Accuracy", lambda s: pct(s["accuracy"])),
        ("Weighted F1", lambda s: pct(s["f1_weighted"])),
        ("Macro F1", lambda s: pct(s["f1_macro"])),
        ("Vulnerable-vs-benign recall", lambda s: pct(s["vulnerable_recall"])),
        ("Vulnerable-vs-benign precision", lambda s: pct(s["vulnerable_precision"])),
        *[(f"F1 {lab}", (lambda lab: lambda s: pct(s["report"][lab]["f1-score"]))(lab)) for lab in LABELS],
        ("Line overlap (Jaccard)", lambda s: pct(s["line_jaccard"])),
        ("Avg latency / snippet", lambda s: num(s["latency_ms"]) + " ms" if s["latency_ms"] else "n/a"),
        ("Avg input tokens", lambda s: num(s["avg_input_tokens"])),
        ("Avg output tokens", lambda s: num(s["avg_output_tokens"])),
    ]
    md = [f"# Model comparison ({len(ids)} test snippets"
          + (f", {missing} skipped because not every model answered" if missing else "") + ")", "",
          "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    md += ["| " + label + " | " + " | ".join(fn(results[n]) for n in names) + " |" for label, fn in rows]
    md += ["", "## Per-class reports", ""]
    for n in names:
        md += [f"### {n}", "```", results[n]["report_text"].rstrip(), "```"]
        if results[n]["confusion_png"]:
            md += [f"![{n}]({results[n]['confusion_png']})", ""]
    (out / "comparison.md").write_text("\n".join(md) + "\n")
    (out / "comparison.json").write_text(json.dumps(
        {n: {k: v for k, v in s.items() if k != "report_text"} for n, s in results.items()}, indent=2))
    print(f"\nWrote {out/'comparison.md'} and {out/'comparison.json'}")


if __name__ == "__main__":
    main()
