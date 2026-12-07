"""Pydantic request/response schemas for the local web command center API."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

API_VERSION = "1.0.0"


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="ignore")


# ---------- run ----------

class RunStartRequest(_Lenient):
    """Mirror of `ui.services.runner.RunConfig` (T65).

    `live`/`live_confirm` are checked in the endpoint (HTTP 400, not 422) so the
    safety gate message is explicit.
    """

    mode: Literal["home", "builder"] = "builder"
    live: bool = False
    live_confirm: str = ""
    loop: bool = False
    auto_nav: bool = True
    debug_out: str = ""
    serial: Optional[str] = Field(default=None, max_length=128)
    min_gold: Optional[int] = Field(default=None, ge=0)
    min_elixir: Optional[int] = Field(default=None, ge=0)
    min_de: Optional[int] = Field(default=None, ge=0)
    max_skips: Optional[int] = Field(default=None, ge=0)
    bb_max_stage: int = Field(default=2, ge=1, le=2)
    bb_fast_deploy: bool = False
    no_memory: bool = False
    memory_file: Optional[str] = None


class RunStopRequest(_Lenient):
    timeout_s: float = Field(default=5.0, gt=0, le=60)


# ---------- config ----------

class ConfigUpdateRequest(_Lenient):
    """`None` = keep current value. Empty/masked `llm_api_key` keeps the stored key."""

    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_timeout_s: Optional[str | float | int] = None
    llm_reasoning_effort: Optional[str] = None
    cocbot_min_gold: Optional[str | int] = None
    cocbot_min_elixir: Optional[str | int] = None
    cocbot_min_dark_elixir: Optional[str | int] = None
    cocbot_max_skips: Optional[str | int] = None
    min_gold: Optional[str | int] = None
    min_elixir: Optional[str | int] = None
    min_dark_elixir: Optional[str | int] = None
    max_skips: Optional[str | int] = None

    def to_env_changes(self) -> dict[str, Optional[str]]:
        dumped = self.model_dump()
        aliases = {
            "min_gold": "cocbot_min_gold",
            "min_elixir": "cocbot_min_elixir",
            "min_dark_elixir": "cocbot_min_dark_elixir",
            "max_skips": "cocbot_max_skips",
        }
        for short_name, canonical in aliases.items():
            alias_val = dumped.pop(short_name, None)
            if dumped.get(canonical) is None and alias_val is not None:
                dumped[canonical] = alias_val
        out: dict[str, Optional[str]] = {}
        for name, value in dumped.items():
            out[name.upper()] = None if value is None else str(value)
        return out


class LLMTestRequest(_Lenient):
    base_url: Optional[str] = None
    model: Optional[str] = None
    api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    llm_api_key: Optional[str] = None


# ---------- memory ----------

class MemoryResetRequest(_Lenient):
    confirm: str = ""


# ---------- responses ----------

class HealthResponse(BaseModel):
    ok: bool = True
    version: str = API_VERSION
    repo_root: str


class ErrorResponse(BaseModel):
    detail: Any
