"""Request and response bodies for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class GenerateRequest(BaseModel):
    model: str
    prompt: str = Field(min_length=1, max_length=8000)
    max_tokens: int = Field(default=64, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class EvalItemIn(BaseModel):
    id: str = ""
    prompt: str = Field(min_length=1, max_length=8000)
    expected: str = Field(min_length=1, max_length=4000)


class BenchmarkRequest(BaseModel):
    model: str
    max_tokens: int = Field(default=64, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    items: list[EvalItemIn] | None = None

    @field_validator("items")
    @classmethod
    def limit_items(cls, items: list[EvalItemIn] | None) -> list[EvalItemIn] | None:
        if items is not None and len(items) == 0:
            raise ValueError("items must not be empty when provided")
        if items is not None and len(items) > 100:
            raise ValueError("at most 100 items")
        return items


class RegisterModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    base_url: str = Field(min_length=1, max_length=500)
    model_id: str = Field(min_length=1, max_length=200)
    api_key: str = "not-needed"


class ModelOut(BaseModel):
    name: str
    kind: str


class SystemOut(BaseModel):
    process_rss_bytes: int
    system_memory_total_bytes: int
    system_memory_used_bytes: int
    cpu_percent: float


class HealthOut(BaseModel):
    status: str
    version: str


class ErrorOut(BaseModel):
    detail: Any
