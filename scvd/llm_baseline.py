"""LLM API baseline: few-shot classification with Claude or GPT, returning structured JSON.

Environment variables:
    ANTHROPIC_API_KEY, SCVD_CLAUDE_MODEL (default: claude-sonnet-5-5)
    OPENAI_API_KEY,    SCVD_OPENAI_MODEL (set this to the GPT model you want to compare)
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Callable, Optional

from pydantic import ValidationError

from .prompts import SYSTEM_PROMPT, build_messages
from .schema import Prediction

MAX_RETRIES = 3


def parse_llm_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates ```json fences and stray prose)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object in model output")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            esc = (c == "\\") and not esc
            if c == '"' and not esc:
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("Unbalanced JSON in model output")


def to_prediction(text: str, model: str, **meta) -> Prediction:
    data = parse_llm_json(text)
    data["label"] = str(data.get("label", "")).upper()
    # Keep label and findings consistent: a BENIGN verdict has no findings.
    if data["label"] == "BENIGN":
        data["findings"] = []
    for f in data.get("findings", []):
        f["type"] = str(f.get("type", "")).upper()
    return Prediction(model=model, raw=text, **data, **meta)


# ---------------------------------------------------------------- providers

def _call_claude(code: str) -> tuple[str, dict]:
    import anthropic

    client = anthropic.Anthropic()
    model = os.getenv("SCVD_CLAUDE_MODEL", "claude-sonnet-5-5")
    resp = client.messages.create(
        model=model,
        max_tokens=1024,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=build_messages(code),
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    return text, {"model": model, "input_tokens": resp.usage.input_tokens,
                  "output_tokens": resp.usage.output_tokens}


def _call_openai(code: str) -> tuple[str, dict]:
    from openai import OpenAI

    client = OpenAI()
    model = os.environ.get("SCVD_OPENAI_MODEL")
    if not model:
        raise RuntimeError("Set SCVD_OPENAI_MODEL to the GPT model you want to compare")
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, *build_messages(code)],
    )
    text = resp.choices[0].message.content or ""
    return text, {"model": model, "input_tokens": resp.usage.prompt_tokens,
                  "output_tokens": resp.usage.completion_tokens}


PROVIDERS: dict[str, Callable[[str], tuple[str, dict]]] = {
    "claude": _call_claude,
    "openai": _call_openai,
}


def classify(code: str, provider: str = "claude",
             call: Optional[Callable[[str], tuple[str, dict]]] = None) -> Prediction:
    """Classify one snippet. Retries on API errors and on malformed / off-schema JSON."""
    call = call or PROVIDERS[provider]
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        t0 = time.perf_counter()
        try:
            text, meta = call(code)
            latency = (time.perf_counter() - t0) * 1000
            model = meta.pop("model", provider)
            return to_prediction(text, model=model, latency_ms=round(latency, 1), **meta)
        except (ValueError, ValidationError, json.JSONDecodeError) as e:
            last_err = e  # bad output: ask again
        except Exception as e:  # network / rate limit
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{provider} failed after {MAX_RETRIES} attempts: {last_err}")
