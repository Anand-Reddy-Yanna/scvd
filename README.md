# SCVD: Smart Contract Vulnerability Detection with Fine-tuned Transformers and LLM APIs

Classifies Solidity code into four classes and explains the finding as structured JSON:

| Label | Vulnerability |
|---|---|
| `VUR` | Re-entrancy |
| `PRI` | Access control / privilege |
| `IRR` | Integer overflow / underflow |
| `BENIGN` | None of the above |

The project compares three approaches on the same test split:

1. **CodeBERT** (125M, encoder): full fine-tuning, 512-token window, class-weighted loss
2. **Phi-3 Mini** (3.8B, decoder): LoRA (r=8, α=16, dropout 0.05, ~12.6M trainable params, 0.33%)
3. **LLM API baseline** (Claude / GPT): few-shot prompting, no training, JSON output with lines + explanation

All three return the same schema and sit behind one FastAPI endpoint.

Originally a B.Tech thesis (Gogula Dheeraj, Yanna Anand Reddy; supervisor Dr. Jaydeep Howlader).
v2 adds the LLM API baseline, structured output, the API service and the evaluation harness.

## Architecture

```
                 ┌──────────────── scvd/schema.py: Prediction {label, confidence, findings[{type, lines, explanation}]}
Solidity code ──►│
  POST /analyze  ├─ claude / openai ─► prompts.py (system + 4 few-shot, numbered lines) ─► llm_baseline.py (parse, validate, retry)
                 ├─ codebert ─────────► codebert.py (softmax over 4 classes) ─► locate.py (line hints)
                 └─ phi3 ─────────────► phi3_lora.py (scores each label's log-likelihood) ─► locate.py
                                                        │
scripts/evaluate.py ◄── results/preds_*.jsonl ◄─────────┘   accuracy, weighted/macro F1, per-class F1,
                                                             vulnerable-vs-benign recall, line overlap, latency, tokens
```

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env            # add API keys

# 1. data -> 70/20/10 split
git clone https://github.com/smartbugs/smartbugs-curated
python scripts/build_dataset.py --smartbugs smartbugs-curated/dataset --benign <safe_contracts_dir> --out data/dataset.jsonl
python scripts/split_data.py --input data/dataset.jsonl --out data/splits
#   (no data yet? use data/demo_dataset.jsonl to smoke-test the pipeline)

# 2. fine-tuned models (GPU)
python -m scvd.codebert train  --data data/splits --out models/codebert
python -m scvd.codebert predict --model models/codebert --out results/preds_codebert.jsonl
python -m scvd.phi3_lora train --data data/splits --out models/phi3-lora
python -m scvd.phi3_lora predict --model models/phi3-lora --out results/preds_phi3.jsonl

# 3. LLM API baseline (resumable)
python scripts/run_llm_baseline.py --provider claude --out results/preds_claude.jsonl
python scripts/run_llm_baseline.py --provider openai --out results/preds_openai.jsonl

# 4. compare
python scripts/evaluate.py --pred CodeBERT=results/preds_codebert.jsonl --pred Phi-3=results/preds_phi3.jsonl \
    --pred Claude=results/preds_claude.jsonl --pred GPT=results/preds_openai.jsonl --out results

# 5. serve
uvicorn api.main:app --reload
```

### API

`GET /health` shows which models are configured. `POST /analyze`:

```json
{"code": "pragma solidity ^0.7.0; contract Bank { ... }", "models": ["claude", "codebert"]}
```

Response:

```json
{"results": [
  {"label": "VUR", "confidence": 0.95, "model": "claude-sonnet-5-5", "latency_ms": 2140.5,
   "input_tokens": 1630, "output_tokens": 88,
   "findings": [{"type": "VUR", "lines": [6, 8],
                 "explanation": "Ether is sent on line 6 before the balance is zeroed on line 8 ..."}]},
  {"label": "VUR", "confidence": 0.81, "model": "codebert-ft", "latency_ms": 38.2,
   "findings": [{"type": "VUR", "lines": [6], "explanation": "External call found ... (heuristic line hint)"}]}
]}
```

## Results

### Thesis results (original 449-snippet dataset, 10% test split)

| Metric | Phi-3 Mini (LoRA) | CodeBERT (full FT) |
|---|---|---|
| Accuracy | 60.0% | 66.7% |
| Weighted F1 | 56.5% | 64.2% |
| Training time | 513.7 s | 323.3 s |
| Trainable params | 12.6M (0.34%) | 124.6M (full) |

Per-class F1, CodeBERT: BENIGN 0.84, PRI 0.50, VUR 0.36 (precision 1.00), IRR 0.47.

### v2 comparison

Run step 4 to generate `results/comparison.md`. Paste the table here once you have it.

## Design decisions

- **One schema for every model** (`scvd/schema.py`), so the API and evaluator don't care which model answered.
- **Numbered lines in the prompt** so the LLM cites real line numbers instead of guessing.
- **Validation + retry** on the LLM output: malformed or off-schema JSON triggers another call instead of a crash.
- **Temperature 0** and a fixed prompt for repeatable runs.
- **Phi-3 is scored, not parsed**: we compare the log-likelihood of each label rather than parsing generated text, which removes "invalid answer" cases.
- **Class-weighted loss** for CodeBERT because the dataset is dominated by BENIGN.
- **Fair comparison**: the evaluator only scores ids every model answered.
- **Label-leak guard**: SmartBugs bug-marker comments are blanked before training.

## Limitations

- Small dataset; per-class numbers on a 10% test split have wide error bars.
- Line hints for CodeBERT/Phi-3 are regex heuristics, not model attributions.
- The LLM baseline may have seen public SmartBugs contracts during pre-training.

## Tests

```bash
pytest -q
```
Run without GPUs, model weights or API keys (the LLM is replaced with a fake provider).
