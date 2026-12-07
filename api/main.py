"""FastAPI service: POST Solidity code, get structured vulnerability findings from one or more models.

    uvicorn api.main:app --reload
    curl -X POST localhost:8000/analyze -H 'Content-Type: application/json' \
         -d '{"code": "pragma solidity ^0.7.0; ...", "models": ["claude", "codebert"]}'

Fine-tuned models load lazily from SCVD_CODEBERT_DIR / SCVD_PHI3_DIR (default models/...).
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scvd import __version__  # noqa: E402
from scvd.llm_baseline import classify  # noqa: E402
from scvd.schema import AnalyzeRequest, AnalyzeResponse, Prediction  # noqa: E402

app = FastAPI(title="SCVD - Smart Contract Vulnerability Detection", version=__version__)

CODEBERT_DIR = os.getenv("SCVD_CODEBERT_DIR", "models/codebert")
PHI3_DIR = os.getenv("SCVD_PHI3_DIR", "models/phi3-lora")


@lru_cache(maxsize=1)
def _codebert():
    from scvd.codebert import CodeBERTDetector
    return CodeBERTDetector(CODEBERT_DIR)


@lru_cache(maxsize=1)
def _phi3():
    from scvd.phi3_lora import Phi3Detector
    return Phi3Detector(PHI3_DIR)


def _available() -> dict:
    return {
        "claude": bool(os.getenv("ANTHROPIC_API_KEY")),
        "openai": bool(os.getenv("OPENAI_API_KEY") and os.getenv("SCVD_OPENAI_MODEL")),
        "codebert": Path(CODEBERT_DIR, "config.json").exists(),
        "phi3": Path(PHI3_DIR, "adapter_config.json").exists(),
    }


def _run(name: str, code: str) -> Prediction:
    if name in ("claude", "openai"):
        return classify(code, provider=name)
    if name == "codebert":
        return _codebert().predict(code)
    if name == "phi3":
        return _phi3().predict(code)
    raise ValueError(name)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "models": _available()}


@app.post("/analyze", response_model=AnalyzeResponse, response_model_exclude={"results": {"__all__": {"raw"}}})
async def analyze(req: AnalyzeRequest):
    avail = _available()
    unavailable = [m for m in req.models if not avail[m]]
    if unavailable:
        raise HTTPException(400, f"Model(s) not configured: {unavailable}. See GET /health.")
    results = []
    for m in dict.fromkeys(req.models):  # de-duplicate, keep order
        try:
            results.append(await run_in_threadpool(_run, m, req.code))
        except Exception as e:
            raise HTTPException(502, f"{m} failed: {e}") from e
    return AnalyzeResponse(results=results)
