"""Ingestion: validate, fingerprint and parse uploaded bytes. Nothing is registered unless parsing succeeds.

Uploaded bytes are data only: no macros, formulas, archives or data-provided paths are ever executed or
followed. The parser configuration is recorded so every consumer re-parses identically.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from typing import Any

import pandas as pd

from atlas.config import Settings

PARSER_VERSION = "1.0.0"
ALLOWED_EXTENSIONS = {".csv": "csv", ".parquet": "parquet"}
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\- ]{0,127}$")


class IngestionError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def safe_filename(name: str) -> str:
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    if base != name or not _SAFE_NAME.match(base) or ".." in base:
        raise IngestionError(
            "unsafe_filename", f"filename {name!r} is not allowed; use letters, digits, . _ - and spaces"
        )
    return base


def detect_format(filename: str) -> str:
    lower = filename.lower()
    for ext, fmt in ALLOWED_EXTENSIONS.items():
        if lower.endswith(ext):
            return fmt
    raise IngestionError(
        "unsupported_format", f"{filename!r}: only {', '.join(ALLOWED_EXTENSIONS)} are accepted"
    )


def parser_config(fmt: str) -> dict[str, Any]:
    if fmt == "csv":
        return {
            "parser_version": PARSER_VERSION,
            "format": "csv",
            "sep": ",",
            "encoding": "utf-8",
            "header": 0,
        }
    return {"parser_version": PARSER_VERSION, "format": "parquet"}


def parse_bytes(data: bytes, config: dict[str, Any], settings: Settings) -> pd.DataFrame:
    try:
        if config["format"] == "csv":
            # pandas silently renames repeated headers (a, a.1); read the raw header first so they are refused
            first = data.split(b"\n", 1)[0].decode(config["encoding"])
            header = next(csv.reader([first], delimiter=config["sep"]), [])
            if len(set(header)) != len(header):
                raise IngestionError("duplicate_columns", "column names must be unique")
            df = pd.read_csv(
                io.BytesIO(data),
                sep=config["sep"],
                encoding=config["encoding"],
                header=config["header"],
                low_memory=False,
                nrows=settings.max_rows + 1,
            )
        else:
            df = pd.read_parquet(io.BytesIO(data))
    except IngestionError:
        raise
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError, OSError) as exc:
        raise IngestionError("parse_error", f"could not parse the file: {exc}") from exc
    if len(df) > settings.max_rows:
        raise IngestionError("too_many_rows", f"more than {settings.max_rows} rows")
    if df.shape[1] > settings.max_columns:
        raise IngestionError(
            "too_many_columns", f"{df.shape[1]} columns exceed the limit of {settings.max_columns}"
        )
    if df.shape[1] == 0 or len(df) == 0:
        raise IngestionError("empty", "the file has no rows or no columns")
    cols = [str(c) for c in df.columns]
    if any(c.startswith("Unnamed:") or not c.strip() for c in cols):
        raise IngestionError("bad_header", "every column needs a non-empty name")
    if len(set(cols)) != len(cols):
        raise IngestionError("duplicate_columns", "column names must be unique")
    df.columns = cols
    return df


def validate_upload(filename: str, data: bytes, settings: Settings) -> tuple[str, str, str]:
    name = safe_filename(filename)
    fmt = detect_format(name)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise IngestionError("too_large", f"upload exceeds {settings.max_upload_mb} MB")
    if not data:
        raise IngestionError("empty", "the upload is empty")
    return name, fmt, hashlib.sha256(data).hexdigest()


def schema_of(df: pd.DataFrame) -> list[dict[str, str]]:
    return [{"name": c, "physical_type": str(df[c].dtype)} for c in df.columns]
