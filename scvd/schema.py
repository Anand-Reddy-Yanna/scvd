"""Structured output schema shared by every detector (LLM, CodeBERT, Phi-3) and the API."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

VulnType = Literal["BENIGN", "PRI", "VUR", "IRR"]


class Finding(BaseModel):
    type: VulnType
    lines: List[int] = Field(default_factory=list, description="1-based line numbers involved")
    explanation: str = ""

    @field_validator("lines")
    @classmethod
    def _positive_sorted(cls, v: List[int]) -> List[int]:
        return sorted({int(x) for x in v if int(x) > 0})


class Prediction(BaseModel):
    """One model's verdict on one contract snippet."""

    label: VulnType = Field(description="Primary class, used for metrics")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    findings: List[Finding] = Field(default_factory=list)
    model: str = ""
    latency_ms: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    raw: Optional[str] = Field(default=None, description="Raw model text, for debugging")


class AnalyzeRequest(BaseModel):
    code: str = Field(min_length=1, max_length=200_000)
    models: List[Literal["claude", "openai", "codebert", "phi3"]] = Field(default_factory=lambda: ["claude"])


class AnalyzeResponse(BaseModel):
    results: List[Prediction]
