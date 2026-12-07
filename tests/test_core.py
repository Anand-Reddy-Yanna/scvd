"""Tests that run without GPUs, model weights or API keys.

    pytest -q        (or: python tests/test_core.py)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scvd.data import load_records, number_lines, split_records  # noqa: E402
from scvd.labels import normalize_label  # noqa: E402
from scvd.llm_baseline import classify, parse_llm_json  # noqa: E402
from scvd.locate import locate  # noqa: E402
from scvd.prompts import build_messages  # noqa: E402

DEMO = ROOT / "data" / "demo_dataset.jsonl"


def test_label_aliases():
    assert normalize_label("Yes, VUR") == "VUR"
    assert normalize_label("No, Benign") == "BENIGN"
    assert normalize_label("reentrancy") == "VUR"


def test_split_ratios():
    recs = load_records(DEMO) * 10  # 180 rows
    for i, r in enumerate(recs):
        r = dict(r)
        recs[i] = {**r, "id": f"x{i}"}
    tr, va, te = split_records(recs)
    assert len(tr) + len(va) + len(te) == len(recs)
    assert abs(len(tr) / len(recs) - 0.7) < 0.02
    assert abs(len(va) / len(recs) - 0.2) < 0.02
    assert not ({r["id"] for r in tr} & {r["id"] for r in te})


def test_number_lines():
    assert number_lines("a\nb").splitlines()[1].strip().startswith("2|")


def test_parse_fenced_json_with_prose():
    txt = 'Sure!\n```json\n{"label": "VUR", "findings": [{"type": "VUR", "lines": [3], "explanation": "a {b}"}]}\n```'
    assert parse_llm_json(txt)["findings"][0]["explanation"] == "a {b}"


def test_classify_with_fake_provider_and_retry():
    calls = {"n": 0}

    def fake(code):
        calls["n"] += 1
        if calls["n"] == 1:
            return "not json at all", {"model": "fake"}
        return json.dumps({"label": "vur", "confidence": 0.9,
                           "findings": [{"type": "vur", "lines": [8, 6, 6], "explanation": "x"}]}), \
            {"model": "fake", "input_tokens": 10, "output_tokens": 5}

    p = classify("contract A {}", call=fake)
    assert calls["n"] == 2
    assert p.label == "VUR" and p.findings[0].lines == [6, 8] and p.input_tokens == 10


def test_benign_drops_findings():
    p = classify("x", call=lambda c: ('{"label":"BENIGN","findings":[{"type":"PRI","lines":[1]}]}', {}))
    assert p.label == "BENIGN" and p.findings == []


def test_prompt_has_four_shots_plus_query():
    msgs = build_messages("contract A {}")
    assert len(msgs) == 9 and msgs[-1]["role"] == "user"


def test_locator_finds_external_call():
    rec = next(r for r in load_records(DEMO) if r["id"] == "demo01")
    lines = locate(rec["code"], "VUR")[0].lines
    assert 5 in lines


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
