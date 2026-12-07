"""Shared metric helpers for the evaluation script."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from .labels import LABELS


def score(gold: List[str], pred: List[str]) -> Dict:
    p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=LABELS, average="weighted",
                                                 zero_division=0)
    macro_f1 = precision_recall_fscore_support(gold, pred, labels=LABELS, average="macro",
                                               zero_division=0)[2]
    # Binary view: is it vulnerable at all? (what an auditor cares about first)
    gb = [g != "BENIGN" for g in gold]
    pb = [x != "BENIGN" for x in pred]
    bp, br, bf, _ = precision_recall_fscore_support(gb, pb, average="binary", zero_division=0)
    return {
        "accuracy": accuracy_score(gold, pred),
        "precision_weighted": p, "recall_weighted": r, "f1_weighted": f, "f1_macro": macro_f1,
        "vulnerable_precision": bp, "vulnerable_recall": br, "vulnerable_f1": bf,
        "report": classification_report(gold, pred, labels=LABELS, zero_division=0, output_dict=True),
        "report_text": classification_report(gold, pred, labels=LABELS, zero_division=0, digits=2),
        "confusion": confusion_matrix(gold, pred, labels=LABELS).tolist(),
    }


def line_overlap(gold_lines: List[int], pred_lines: List[int]) -> float | None:
    """Jaccard overlap between annotated and predicted vulnerable lines (if gold lines exist)."""
    if not gold_lines:
        return None
    g, p = set(gold_lines), set(pred_lines)
    return len(g & p) / len(g | p) if (g | p) else 1.0


def safe_mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None
