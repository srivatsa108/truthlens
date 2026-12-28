"""Request and response schemas. Unknown fields are rejected."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class JobParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    folder: Literal["data", "sample", "testdata"] | None = None
    steps: int | None = Field(default=None, ge=1, le=200)
    delay: float | None = Field(default=None, ge=0, le=5)
    limit: int | None = Field(default=None, ge=5, le=1000)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    params: JobParams = JobParams()


class PromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(pattern=r"^v\d{4}$")


class FreezeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frozen: bool
    phrase: str = Field(default="", max_length=64)


class UrlRequest(BaseModel):
    model_config = {"extra": "forbid"}

    url: str = Field(min_length=1, max_length=2000)
    stability: bool = False
