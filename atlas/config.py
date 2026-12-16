"""Settings, validated at startup. Invalid configuration fails before any work starts."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ConfigError(RuntimeError):
    pass


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    env: str = Field(default="local", pattern=r"^(local|test|ci)$")
    data_root: Path = Path(".atlas/data")
    artifact_root: Path = Path(".atlas/artifacts")
    db_path: Path = Path(".atlas/atlas.db")
    max_upload_mb: int = Field(default=200, ge=1, le=4096)
    max_rows: int = Field(default=5_000_000, ge=1)
    max_columns: int = Field(default=2_000, ge=1)
    max_workers: int = Field(default=1, ge=1, le=64)
    max_trials: int = Field(default=20, ge=1, le=1000)
    lease_seconds: float = Field(default=60.0, gt=0)
    llm_provider: str = Field(default="none", pattern=r"^(none|fake)$")
    allow_external_raw_data: bool = False
    show_rows: bool = True
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)

    @field_validator("allow_external_raw_data")
    @classmethod
    def _raw_data_stays_local(cls, v: bool) -> bool:
        # Phases 0-2 have no provider at all; the flag exists so the default is explicit and auditable.
        if v:
            raise ValueError("ATLAS_ALLOW_EXTERNAL_RAW_DATA=true is not supported in this release")
        return v

    @field_validator("host")
    @classmethod
    def _localhost_only(cls, v: str) -> str:
        if v not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(
                "binding beyond localhost needs authentication, which this release does not ship"
            )
        return v


_ENV_MAP = {
    "ATLAS_ENV": "env",
    "ATLAS_DATA_ROOT": "data_root",
    "ATLAS_ARTIFACT_ROOT": "artifact_root",
    "ATLAS_DB_PATH": "db_path",
    "ATLAS_MAX_UPLOAD_MB": "max_upload_mb",
    "ATLAS_MAX_ROWS": "max_rows",
    "ATLAS_MAX_COLUMNS": "max_columns",
    "ATLAS_MAX_WORKERS": "max_workers",
    "ATLAS_MAX_TRIALS": "max_trials",
    "ATLAS_LEASE_SECONDS": "lease_seconds",
    "ATLAS_LLM_PROVIDER": "llm_provider",
    "ATLAS_ALLOW_EXTERNAL_RAW_DATA": "allow_external_raw_data",
    "ATLAS_SHOW_ROWS": "show_rows",
    "ATLAS_HOST": "host",
    "ATLAS_PORT": "port",
}


def load_settings(environ: dict[str, str] | None = None) -> Settings:
    environ = dict(os.environ if environ is None else environ)
    raw = {field: environ[key] for key, field in _ENV_MAP.items() if key in environ}
    if "allow_external_raw_data" in raw:
        raw["allow_external_raw_data"] = raw["allow_external_raw_data"].strip().lower() in {
            "1",
            "true",
            "yes",
        }
    try:
        return Settings(**raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid ATLAS configuration: {exc}") from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
