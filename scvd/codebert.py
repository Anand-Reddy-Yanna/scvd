"""CodeBERT full fine-tuning (125M encoder) for 4-class vulnerability classification.

Thesis settings: full fine-tune, max length 512 tokens.

    python -m scvd.codebert train --data data/splits --out models/codebert
    python -m scvd.codebert predict --model models/codebert --test data/splits/test.jsonl \
        --out results/preds_codebert.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import load_records, save_jsonl
from .labels import ID2LABEL, LABEL2ID, LABELS
from .locate import locate
from .schema import Prediction

BASE_MODEL = "microsoft/codebert-base"
MAX_LEN = 512


def train(data_dir: str, out_dir: str, epochs: int = 10, lr: float = 2e-5, batch: int = 8,
          seed: int = 42) -> None:
    import torch
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.utils.class_weight import compute_class_weight
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                              TrainingArguments, EarlyStoppingCallback, set_seed)

    set_seed(seed)
    tr = load_records(Path(data_dir) / "train.jsonl")
    va = load_records(Path(data_dir) / "val.jsonl")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    def to_ds(recs):
        ds = Dataset.from_dict({"text": [r["code"] for r in recs],
                                "label": [LABEL2ID[r["label"]] for r in recs]})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN), batched=True)

    ds_tr, ds_va = to_ds(tr), to_ds(va)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)

    # Class-weighted loss: the dataset is dominated by BENIGN, which hurt VUR/IRR recall.
    y = np.array([LABEL2ID[r["label"]] for r in tr])
    present = np.unique(y)
    w = np.ones(len(LABELS), dtype=np.float32)
    w[present] = compute_class_weight("balanced", classes=present, y=y)
    weights = torch.tensor(w)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop("labels")
            out = model(**inputs)
            loss = torch.nn.functional.cross_entropy(out.logits, labels,
                                                     weight=weights.to(out.logits.device))
            return (loss, out) if return_outputs else loss

    def metrics(p):
        preds = p.predictions.argmax(-1)
        return {"accuracy": accuracy_score(p.label_ids, preds),
                "f1_weighted": f1_score(p.label_ids, preds, average="weighted")}

    args = TrainingArguments(
        output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
        weight_decay=0.01, warmup_ratio=0.1, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1_weighted", save_total_limit=1,
        logging_steps=10, fp16=torch.cuda.is_available(), report_to=[], seed=seed,
    )
    trainer = WeightedTrainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
                              processing_class=tok, compute_metrics=metrics,
                              callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    Path(out_dir, "train_info.json").write_text(json.dumps(
        {"train_seconds": round(elapsed, 1), "trainable_params": n_train}, indent=2))
    print(f"Saved to {out_dir} | {elapsed:.1f}s | trainable params {n_train:,}")


class CodeBERTDetector:
    def __init__(self, model_dir: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def predict(self, code: str) -> Prediction:
        t0 = time.perf_counter()
        enc = self.tok(code, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            probs = self.model(**enc).logits.softmax(-1)[0].cpu().numpy()
        idx = int(probs.argmax())
        label = ID2LABEL[idx]
        return Prediction(label=label, confidence=round(float(probs[idx]), 4),
                          findings=locate(code, label), model="codebert-ft",
                          latency_ms=round((time.perf_counter() - t0) * 1000, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/splits")
    t.add_argument("--out", default="models/codebert")
    t.add_argument("--epochs", type=int, default=10)
    p = sub.add_parser("predict")
    p.add_argument("--model", default="models/codebert")
    p.add_argument("--test", default="data/splits/test.jsonl")
    p.add_argument("--out", default="results/preds_codebert.jsonl")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.data, a.out, epochs=a.epochs)
    else:
        det = CodeBERTDetector(a.model)
        rows = []
        for r in load_records(a.test):
            pred = det.predict(r["code"])
            rows.append({"id": r["id"], "gold": r["label"], **pred.model_dump(exclude={"raw"})})
        save_jsonl(rows, a.out)
        print(f"Wrote {len(rows)} predictions to {a.out}")


if __name__ == "__main__":
    main()
