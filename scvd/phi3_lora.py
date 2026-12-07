"""Phi-3 Mini (3.8B) LoRA fine-tuning as a generative classifier.

Thesis settings: LoRA rank 8, alpha 16, dropout 0.05 (~12.6M trainable params, 0.34%),
EOS token used as padding, prompt -> completion format, 128-token window.
(--max-len lets you raise the window; the thesis noted 128 tokens was a limitation.)

    python -m scvd.phi3_lora train --data data/splits --out models/phi3-lora
    python -m scvd.phi3_lora predict --model models/phi3-lora --test data/splits/test.jsonl \
        --out results/preds_phi3.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .data import load_records, save_jsonl
from .labels import LABELS
from .locate import locate
from .schema import Prediction

BASE_MODEL = "microsoft/Phi-3-mini-4k-instruct"
LORA = dict(r=8, lora_alpha=16, lora_dropout=0.05,
            # All linear layers: 32 layers x 8*(3072+9216 + 3072+3072 + 3072+16384 + 8192+3072)
            # = 12,582,912 trainable params (~0.33% of 3.8B), matching the thesis.
            target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"])

PROMPT = ("### Instruction: Classify the Solidity code as BENIGN, PRI (access control), "
          "VUR (re-entrancy) or IRR (integer overflow).\n### Code:\n{code}\n### Label:")


def _prompt(code: str, tok, max_len: int) -> str:
    # Truncate the *code* so the instruction and label slot always fit in the window.
    budget = max_len - len(tok(PROMPT.format(code=""))["input_ids"]) - 4
    ids = tok(code, add_special_tokens=False)["input_ids"][:max(budget, 16)]
    return PROMPT.format(code=tok.decode(ids))


def train(data_dir: str, out_dir: str, epochs: int = 3, lr: float = 2e-4, max_len: int = 128,
          batch: int = 4, seed: int = 42) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                              set_seed)

    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.pad_token = tok.eos_token  # EOS padding for the decoder
    tok.padding_side = "right"

    def encode(rec):
        prompt = _prompt(rec["code"], tok, max_len)
        p_ids = tok(prompt)["input_ids"]
        c_ids = tok(" " + rec["label"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = (p_ids + c_ids)[: max_len + len(c_ids)]
        labels = [-100] * len(p_ids) + c_ids  # loss only on the completion
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels[: len(ids)]}

    def collate(batch_):
        m = max(len(b["input_ids"]) for b in batch_)
        pad = lambda seq, v: seq + [v] * (m - len(seq))
        return {
            "input_ids": torch.tensor([pad(b["input_ids"], tok.pad_token_id) for b in batch_]),
            "attention_mask": torch.tensor([pad(b["attention_mask"], 0) for b in batch_]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch_]),
        }

    tr = Dataset.from_list(load_records(Path(data_dir) / "train.jsonl")).map(encode)
    va = Dataset.from_list(load_records(Path(data_dir) / "val.jsonl")).map(encode)
    keep = ["input_ids", "attention_mask", "labels"]
    tr = tr.remove_columns([c for c in tr.column_names if c not in keep])
    va = va.remove_columns([c for c in va.column_names if c not in keep])

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
        gradient_accumulation_steps=2, warmup_ratio=0.05, eval_strategy="epoch",
        save_strategy="no", logging_steps=10, bf16=torch.cuda.is_available(), report_to=[],
        seed=seed,
    )
    t0 = time.time()
    Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va, data_collator=collate).train()
    elapsed = time.time() - t0
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    Path(out_dir, "train_info.json").write_text(json.dumps(
        {"train_seconds": round(elapsed, 1), "trainable_params": trainable,
         "trainable_pct": round(100 * trainable / total, 2), "max_len": max_len}, indent=2))


class Phi3Detector:
    """Scores each label's completion and picks the most likely one (no free-form parsing)."""

    def __init__(self, adapter_dir: str, max_len: int = 128):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.max_len = torch, max_len
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(adapter_dir)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)
        self.model = PeftModel.from_pretrained(base, adapter_dir).to(self.device).eval()

    def predict(self, code: str) -> Prediction:
        t0 = time.perf_counter()
        prompt = _prompt(code, self.tok, self.max_len)
        p_ids = self.tok(prompt, return_tensors="pt")["input_ids"].to(self.device)
        scores = []
        with self.torch.no_grad():
            for lab in LABELS:
                c = self.tok(" " + lab, add_special_tokens=False, return_tensors="pt")["input_ids"]
                ids = self.torch.cat([p_ids, c.to(self.device)], dim=1)
                logp = self.model(ids).logits.log_softmax(-1)[0, p_ids.shape[1] - 1:-1]
                scores.append(logp.gather(1, c[0].to(self.device)[:, None]).sum().item())
        probs = self.torch.tensor(scores).softmax(0).tolist()
        idx = max(range(len(LABELS)), key=lambda i: probs[i])
        label = LABELS[idx]
        return Prediction(label=label, confidence=round(probs[idx], 4),
                          findings=locate(code, label), model="phi3-mini-lora",
                          latency_ms=round((time.perf_counter() - t0) * 1000, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/splits")
    t.add_argument("--out", default="models/phi3-lora")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--max-len", type=int, default=128)
    p = sub.add_parser("predict")
    p.add_argument("--model", default="models/phi3-lora")
    p.add_argument("--test", default="data/splits/test.jsonl")
    p.add_argument("--out", default="results/preds_phi3.jsonl")
    p.add_argument("--max-len", type=int, default=128)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.data, a.out, epochs=a.epochs, max_len=a.max_len)
    else:
        det = Phi3Detector(a.model, max_len=a.max_len)
        rows = [{"id": r["id"], "gold": r["label"], **det.predict(r["code"]).model_dump(exclude={"raw"})}
                for r in load_records(a.test)]
        save_jsonl(rows, a.out)
        print(f"Wrote {len(rows)} predictions to {a.out}")


if __name__ == "__main__":
    main()
