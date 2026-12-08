"""Tests for the operational scripts: drift snapshots and the API smoke test."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_drift_snapshot_row_and_append(tmp_path, monkeypatch):
    mod = _load("drift_snapshot")
    row = mod.build_row()
    for key in ("snapshot_utc", "data_through", "n_matches", "psi_inn1_total",
                "psi_boundary", "latest_season", "psi_inn1_latest_season"):
        assert key in row
    assert row["n_matches"] > 1000 and row["psi_inn1_total"] > 0

    monkeypatch.setattr(mod, "HISTORY", tmp_path / "hist.csv")
    monkeypatch.setattr("sys.argv", ["drift_snapshot.py"])
    mod.main()
    mod.main()  # same data -> second call must be skipped (no duplicate rows)
    assert len(mod.HISTORY.read_text().strip().splitlines()) == 2  # header + 1 row
    monkeypatch.setattr("sys.argv", ["drift_snapshot.py", "--force"])
    mod.main()
    assert len(mod.HISTORY.read_text().strip().splitlines()) == 3


def test_smoke_script_passes_against_local_app(monkeypatch, capsys):
    from src.api import app

    mod = _load("smoke_test_api")
    client = TestClient(app)

    def fake_call(base, path, payload=None, timeout=30):
        resp = client.post(path, json=payload) if payload is not None else client.get(path)
        return resp.status_code, resp.json()

    monkeypatch.setattr(mod, "call", fake_call)
    monkeypatch.setattr("sys.argv", ["smoke_test_api.py", "--base-url", "http://local", "--max-wait", "5"])
    mod.main()
    assert "ALL CHECKS PASSED" in capsys.readouterr().out
