"""The out-of-process worker must open the same ledger as the command that started it, from any directory."""

from pathlib import Path

from atlas.cli import _worker_env


def test_relative_storage_paths_are_resolved_from_the_callers_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = _worker_env(Path("/repo"), {"PATH": "/bin"})
    assert env["ATLAS_DB_PATH"] == str(tmp_path / ".atlas" / "atlas.db")
    assert env["ATLAS_DATA_ROOT"] == str(tmp_path / ".atlas" / "data")
    assert env["ATLAS_ARTIFACT_ROOT"] == str(tmp_path / ".atlas" / "artifacts")
    assert env["PYTHONPATH"].startswith("/repo")


def test_explicit_paths_are_kept(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "elsewhere" / "ledger.db"
    env = _worker_env(Path("/repo"), {"ATLAS_DB_PATH": str(db), "ATLAS_LOG_LEVEL": "DEBUG"})
    assert env["ATLAS_DB_PATH"] == str(db) and env["ATLAS_LOG_LEVEL"] == "DEBUG"
