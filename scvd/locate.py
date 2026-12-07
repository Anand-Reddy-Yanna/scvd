"""Lightweight line locator for the fine-tuned classifiers.

CodeBERT and Phi-3 only output a class. To give the same JSON shape as the LLM baseline,
we point at the lines that match common patterns for the predicted class. This is a
heuristic hint, not proof; the LLM baseline produces its own lines and explanation.
"""

from __future__ import annotations

import re
from typing import List

from .schema import Finding

_PATTERNS = {
    "VUR": [r"\.call\s*[\({]", r"\.call\.value\s*\(", r"\.send\s*\(", r"\.transfer\s*\(",
            r"delegatecall"],
    "PRI": [r"tx\.origin", r"selfdestruct|suicide\s*\(", r"\bowner\s*=", r"function\s+init\w*\s*\(",
            r"function\s+\w+\s*\([^)]*\)\s*(public|external)(?![^{]*\b(only\w+|require)\b)"],
    "IRR": [r"[\w\]\)]\s*(\+=|-=|\*=)", r"[\w\]\)]\s*[\+\-\*]\s*[\w\(]", r"\bunchecked\s*\{"],
}

_EXPLAIN = {
    "VUR": "External call found; check that state is updated before it (checks-effects-interactions).",
    "PRI": "Privileged operation or weak authorisation pattern; check who can call this.",
    "IRR": "Unchecked arithmetic; check compiler version, SafeMath use and `unchecked` blocks.",
}


def locate(code: str, label: str) -> List[Finding]:
    if label == "BENIGN":
        return []
    lines: List[int] = []
    for i, line in enumerate(code.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith(("//", "*", "/*", "pragma", "import")):
            continue
        if any(re.search(p, line) for p in _PATTERNS[label]):
            lines.append(i)
    return [Finding(type=label, lines=lines, explanation=_EXPLAIN[label] + " (heuristic line hint)")]
