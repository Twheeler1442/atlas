"""Content-addressed artifact store.

Blobs live at ``<root>/sha256/<aa>/<hash>``; the path is derived from the hash, never from user input.
Every read re-hashes the bytes, so a tampered or truncated blob is refused rather than used.
Artifact rows are written inside the caller's transaction, so an artifact is registered if and only if
the result that references it is committed. A blob written by a transaction that later rolls back is an
unreferenced orphan, which is harmless.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from atlas.contracts import Sensitivity
from atlas.metadata import Database, dumps, new_id, utcnow

_HEX64 = re.compile(r"^[0-9a-f]{64}$")

# Artifact types that may be deserialized with joblib (executable serialization).
# Only artifacts produced by ATLAS's own trial tasks qualify; uploads never do.
TRUSTED_EXECUTABLE_TYPES = frozenset({"model_package"})


class ArtifactIntegrityError(RuntimeError):
    pass


class UntrustedArtifactError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ArtifactStore:
    def __init__(self, root: Path | str, db: Database):
        self.root = Path(root)
        self.db = db
        (self.root / "sha256").mkdir(parents=True, exist_ok=True)
        (self.root / "tmp").mkdir(parents=True, exist_ok=True)

    def _blob_path(self, content_hash: str) -> Path:
        if not _HEX64.match(content_hash):
            raise ArtifactIntegrityError(f"invalid content hash {content_hash!r}")
        return self.root / "sha256" / content_hash[:2] / content_hash

    def _write_blob(self, data: bytes) -> str:
        digest = sha256_bytes(data)
        dest = self._blob_path(digest)
        if dest.exists() and sha256_bytes(dest.read_bytes()) == digest:
            return digest
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.root / "tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return digest

    # ------------------------------------------------------------------ writes

    def put_bytes(
        self,
        conn: sqlite3.Connection,
        *,
        project_id: str,
        type: str,
        data: bytes,
        media_type: str,
        sensitivity: Sensitivity,
        schema_version: int = 1,
        run_id: str | None = None,
        producer_task: str | None = None,
        meta: dict[str, Any] | None = None,
        parents: list[tuple[str, str]] | None = None,
    ) -> str:
        digest = self._write_blob(data)
        artifact_id = new_id("art")
        conn.execute(
            """INSERT INTO artifacts(id, project_id, run_id, producer_task, type, schema_version, content_hash,
                                     size_bytes, sensitivity, media_type, meta_json, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                artifact_id,
                project_id,
                run_id,
                producer_task,
                type,
                schema_version,
                digest,
                len(data),
                Sensitivity(sensitivity).value,
                media_type,
                dumps(meta or {}),
                utcnow(),
            ),
        )
        for parent_id, relationship in parents or []:
            conn.execute(
                "INSERT INTO artifact_edges(input_id, output_id, relationship) VALUES (?,?,?)",
                (parent_id, artifact_id, relationship),
            )
        return artifact_id

    def put_json(self, conn: sqlite3.Connection, obj: Any, **kw: Any) -> str:
        return self.put_bytes(conn, data=dumps(obj).encode(), media_type="application/json", **kw)

    def put_frame(self, conn: sqlite3.Connection, df: pd.DataFrame, **kw: Any) -> str:
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        return self.put_bytes(conn, data=buf.getvalue(), media_type="application/vnd.apache.parquet", **kw)

    def put_model(self, conn: sqlite3.Connection, model: Any, *, producer_task: str, **kw: Any) -> str:
        if not producer_task:
            raise UntrustedArtifactError("a model package must name the ATLAS task that produced it")
        buf = io.BytesIO()
        joblib.dump(model, buf)
        return self.put_bytes(
            conn,
            type="model_package",
            data=buf.getvalue(),
            media_type="application/x-joblib",
            producer_task=producer_task,
            **kw,
        )

    # ------------------------------------------------------------------- reads

    def row(self, artifact_id: str) -> sqlite3.Row:
        row = self.db.one("SELECT * FROM artifacts WHERE id = ?", (artifact_id,))
        if row is None:
            raise KeyError(f"unknown artifact {artifact_id}")
        return row

    def get_bytes(self, artifact_id: str) -> bytes:
        row = self.row(artifact_id)
        path = self._blob_path(row["content_hash"])
        if not path.exists():
            raise ArtifactIntegrityError(f"blob missing for {artifact_id}")
        data = path.read_bytes()
        if sha256_bytes(data) != row["content_hash"] or len(data) != row["size_bytes"]:
            raise ArtifactIntegrityError(f"content hash mismatch for {artifact_id}; refusing to use it")
        return data

    def get_json(self, artifact_id: str) -> Any:
        return json.loads(self.get_bytes(artifact_id))

    def get_frame(self, artifact_id: str) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO(self.get_bytes(artifact_id)))

    def load_trusted_model(self, artifact_id: str) -> Any:
        row = self.row(artifact_id)
        if row["type"] not in TRUSTED_EXECUTABLE_TYPES or not row["producer_task"]:
            raise UntrustedArtifactError(f"{artifact_id} is not a model package produced by an ATLAS task")
        task = self.db.one("SELECT kind FROM tasks WHERE id = ?", (row["producer_task"],))
        if task is None or task["kind"] not in {"trial", "final_test"}:
            raise UntrustedArtifactError(f"{artifact_id} names a producer that is not an ATLAS trial task")
        return joblib.load(io.BytesIO(self.get_bytes(artifact_id)))

    def manifest(self, artifact_id: str) -> dict[str, Any]:
        row = self.row(artifact_id)
        parents = self.db.all(
            "SELECT input_id, relationship FROM artifact_edges WHERE output_id = ? ORDER BY input_id",
            (artifact_id,),
        )
        out = dict(row)
        out.pop("meta_json")
        out["meta"] = json.loads(row["meta_json"])
        out["parents"] = [{"artifact_id": p["input_id"], "relationship": p["relationship"]} for p in parents]
        return out
