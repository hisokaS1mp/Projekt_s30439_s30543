"""Wspólny smoke test uruchomionej usługi API (lokalnie lub w kontenerze)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import httpx

SAMPLE_PAYLOAD: dict[str, Any] = {
    "Administrative": 2,
    "Administrative_Duration": 45.5,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 12,
    "ProductRelated_Duration": 320.0,
    "BounceRates": 0.02,
    "ExitRates": 0.05,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def _resolve_api_key(cli_value: str | None, env_file: Path) -> str:
    if cli_value:
        return cli_value
    env_value = os.environ.get("API_KEY")
    if env_value:
        return env_value
    file_value = _read_env_file(env_file).get("API_KEY")
    if file_value:
        return file_value
    raise SystemExit("Brak API_KEY — podaj --api-key, ustaw zmienną środowiskową lub plik .env.")


def _count_predictions(db_path: Path) -> int:
    if not db_path.is_file():
        return 0
    with sqlite3.connect(db_path) as conn:
        table = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='predictions'"
        ).fetchone()
        if table is None:
            return 0
        row = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()
        return int(row[0]) if row else 0


def _fetch_latest_prediction(db_path: Path) -> tuple[int, float, str] | None:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT label, positive_probability, model_version "
            "FROM predictions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return int(row[0]), float(row[1]), str(row[2])


def run_smoke(
    base_url: str,
    api_key: str,
    expected_persistence: str,
    db_path: Path,
    timeout: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    rows_before = _count_predictions(db_path)

    with httpx.Client(base_url=url, timeout=timeout) as client:
        health_resp = client.get("/healthz")
        assert health_resp.status_code == 200, (
            f"GET /healthz returned {health_resp.status_code}: {health_resp.text}"
        )
        health = health_resp.json()
        assert health.get("status") == "ok", f"Unexpected /healthz status: {health}"
        model_version = health.get("model_version")
        assert isinstance(model_version, str) and model_version, (
            f"No model version in /healthz: {health}"
        )
        actual_persistence = health.get("persistence")
        assert actual_persistence == expected_persistence, (
            f"Expected persistence={expected_persistence!r}, got {actual_persistence!r}"
        )

        no_key_resp = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert no_key_resp.status_code == 401, (
            f"POST /predict without token returned {no_key_resp.status_code}, expected 401"
        )

        bad_key_resp = client.post(
            "/predict",
            json=SAMPLE_PAYLOAD,
            headers={"X-API-Key": f"{api_key}-invalid"},
        )
        assert bad_key_resp.status_code == 401, (
            f"POST /predict with invalid token returned {bad_key_resp.status_code}, expected 401"
        )

        invalid_payload = dict(SAMPLE_PAYLOAD)
        invalid_payload.pop("Month")
        bad_payload_resp = client.post(
            "/predict",
            json=invalid_payload,
            headers={"X-API-Key": api_key},
        )
        assert bad_payload_resp.status_code == 422, (
            f"Invalid payload returned {bad_payload_resp.status_code}, expected 422"
        )

        predict_resp = client.post(
            "/predict",
            json=SAMPLE_PAYLOAD,
            headers={"X-API-Key": api_key},
        )
        assert predict_resp.status_code == 200, (
            f"POST /predict returned {predict_resp.status_code}: {predict_resp.text}"
        )
        prediction = predict_resp.json()
        assert set(prediction) == {"label", "positive_probability", "model_version"}, (
            f"Unexpected answer schema for /predict: {prediction}"
        )
        assert prediction["label"] in (0, 1), f"Incorrect label: {prediction}"
        prob = prediction["positive_probability"]
        assert not isinstance(prob, bool) and isinstance(prob, int | float) and 0.0 <= prob <= 1.0
        assert prediction["model_version"] == model_version, (
            f"Different model versions: /healthz={model_version!r}, "
            f"/predict={prediction['model_version']!r}"
        )

    rows_after = _count_predictions(db_path)
    if expected_persistence == "sql":
        assert db_path.is_file(), f"No SQLite file in path {db_path}"
        assert rows_after == rows_before + 1, (
            f"Expected rows increase of 1 ({rows_before} -> {rows_before + 1}), actual {rows_after}"
        )
        latest = _fetch_latest_prediction(db_path)
        assert latest is not None, "No saved row in predictions table."
        latest_label, latest_prob, latest_version = latest
        assert latest_label == prediction["label"]
        assert math.isclose(latest_prob, float(prob), rel_tol=1e-6, abs_tol=1e-9)
        assert latest_version == model_version
    else:
        assert rows_after == rows_before, (
            f"Disabled mode saved record in SQLite ({rows_before} -> {rows_after})"
        )

    return {
        "base_url": url,
        "healthz": health,
        "prediction": prediction,
        "sqlite_rows_before": rows_before,
        "sqlite_rows_after": rows_after,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="API Smoke test (Sprint 4).")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--persistence", choices=("sql", "disabled"), default="sql")
    parser.add_argument("--db-path", type=Path, default=Path("data/predictions.sqlite3"))
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    api_key = _resolve_api_key(args.api_key, args.env_file)
    summary = run_smoke(
        base_url=args.base_url,
        api_key=api_key,
        expected_persistence=args.persistence,
        db_path=args.db_path,
        timeout=args.timeout,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
