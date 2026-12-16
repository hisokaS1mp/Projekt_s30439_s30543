import json
import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

import asi_project.api.main as api_main
from asi_project.api.repository import PredictionRow
from asi_project.model_artifact import DownloadedModel

TEST_API_KEY = "test-secret-api-key"

VALID_PAYLOAD: dict[str, Any] = {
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


class DummyModel:
    classes_ = np.array([0, 1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.ones(len(X), dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(np.array([[0.27, 0.73]]), (len(X), 1))


@pytest.fixture
def client_factory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Callable[[str], AbstractContextManager[tuple[TestClient, Path]]]:
    @contextmanager
    def _build(persistence_mode: str = "disabled") -> Iterator[tuple[TestClient, Path]]:
        db_path = tmp_path / f"predictions_{persistence_mode}.sqlite3"
        monkeypatch.setenv("API_KEY", TEST_API_KEY)
        monkeypatch.setenv("WANDB_ENTITY", "test-entity")
        monkeypatch.setenv("PERSISTENCE_MODE", persistence_mode)
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")

        @contextmanager
        def fake_download_production_model(
            *, entity: str, api_key: str | None = None
        ) -> Iterator[DownloadedModel]:
            yield DownloadedModel(
                path=tmp_path / "fake-model",
                name=f"{entity}/online-shoppers/online-shoppers-model:v0",
                version="v0",
                digest="fake-digest",
            )

        def fake_load_model_package(_path: Path) -> tuple[DummyModel, dict[str, Any]]:
            return DummyModel(), {
                "features": list(VALID_PAYLOAD.keys()),
                "positive_class_label": 1,
            }

        monkeypatch.setattr(api_main, "download_production_model", fake_download_production_model)
        monkeypatch.setattr(api_main, "load_model_package", fake_load_model_package)

        with TestClient(api_main.app) as client:
            yield client, db_path

    return _build


def test_healthz_works_without_api_key(client_factory) -> None:
    with client_factory("disabled") as (client, _db_path):
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "v0",
        "persistence": "disabled",
    }


def test_predict_returns_valid_response(client_factory) -> None:
    with client_factory("disabled") as (client, _db_path):
        response = client.post(
            "/predict",
            json=VALID_PAYLOAD,
            headers={"X-API-Key": TEST_API_KEY},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["label"] == 1
    assert data["positive_probability"] == pytest.approx(0.73)
    assert data["model_version"] == "v0"


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-API-Key": "wrong-key"},
    ],
    ids=["missing-token", "wrong-token"],
)
def test_predict_requires_valid_api_key(client_factory, headers: dict[str, str]) -> None:
    with client_factory("disabled") as (client, _db_path):
        response = client.post("/predict", json=VALID_PAYLOAD, headers=headers)

    assert response.status_code == 401


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.pop("Month"),
        lambda p: p.update({"Administrative": "2"}),
        lambda p: p.update({"BounceRates": 1.5}),
        lambda p: p.update({"Revenue": True}),
    ],
    ids=["missing-field", "wrong-type", "out-of-range", "extra-excluded-field"],
)
def test_predict_returns_422_for_invalid_payload(client_factory, mutator) -> None:
    payload = VALID_PAYLOAD.copy()
    mutator(payload)

    with client_factory("disabled") as (client, _db_path):
        response = client.post(
            "/predict",
            json=payload,
            headers={"X-API-Key": TEST_API_KEY},
        )

    assert response.status_code == 422


def test_predict_persists_record_in_sql_mode(client_factory) -> None:
    with client_factory("sql") as (client, db_path):
        health = client.get("/healthz")
        response = client.post(
            "/predict",
            json=VALID_PAYLOAD,
            headers={"X-API-Key": TEST_API_KEY},
        )

    assert health.status_code == 200
    assert health.json()["persistence"] == "sql"
    assert response.status_code == 200
    assert db_path.exists()

    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        with Session(engine) as session:
            rows = list(session.scalars(select(PredictionRow)))
    finally:
        engine.dispose()

    assert len(rows) == 1
    row = rows[0]
    assert row.payload == VALID_PAYLOAD
    assert row.label == 1
    assert row.positive_probability == pytest.approx(0.73)
    assert row.model_version == "v0"
    assert row.created_at is not None


def test_predict_does_not_persist_in_disabled_mode(client_factory) -> None:
    with client_factory("disabled") as (client, db_path):
        response = client.post(
            "/predict",
            json=VALID_PAYLOAD,
            headers={"X-API-Key": TEST_API_KEY},
        )

    assert response.status_code == 200
    assert not db_path.exists()


def test_predict_logs_structured_json_without_secret(
    client_factory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        caplog.at_level(logging.INFO, logger="asi_project.api"),
        client_factory("disabled") as (client, _db_path),
    ):
        response = client.post(
            "/predict",
            json=VALID_PAYLOAD,
            headers={"X-API-Key": TEST_API_KEY},
        )

    assert response.status_code == 200
    api_records = [rec for rec in caplog.records if rec.name == "asi_project.api"]
    assert len(api_records) == 1

    raw_message = api_records[0].getMessage()
    assert TEST_API_KEY not in raw_message

    entry = json.loads(raw_message)
    assert entry["event"] == "prediction"
    assert entry["model_version"] == "v0"
    assert entry["persistence"] == "disabled"
    assert entry["label"] == 1
    assert entry["positive_probability"] == pytest.approx(0.73)
    assert entry["latency_ms"] >= 0
    assert "timestamp" in entry


def test_model_is_loaded_once_across_multiple_predictions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    download_calls = 0
    load_calls = 0

    monkeypatch.setenv("API_KEY", TEST_API_KEY)
    monkeypatch.setenv("WANDB_ENTITY", "test-entity")
    monkeypatch.setenv("PERSISTENCE_MODE", "disabled")

    @contextmanager
    def counting_download(*, entity: str, api_key: str | None = None) -> Iterator[DownloadedModel]:
        nonlocal download_calls
        download_calls += 1
        yield DownloadedModel(
            path=tmp_path / "fake-model",
            name=f"{entity}/online-shoppers/online-shoppers-model:v0",
            version="v0",
            digest="fake-digest",
        )

    def counting_load(_path: Path) -> tuple[DummyModel, dict[str, Any]]:
        nonlocal load_calls
        load_calls += 1
        return DummyModel(), {
            "features": list(VALID_PAYLOAD.keys()),
            "positive_class_label": 1,
        }

    monkeypatch.setattr(api_main, "download_production_model", counting_download)
    monkeypatch.setattr(api_main, "load_model_package", counting_load)

    with TestClient(api_main.app) as client:
        first = client.post("/predict", json=VALID_PAYLOAD, headers={"X-API-Key": TEST_API_KEY})
        second = client.post("/predict", json=VALID_PAYLOAD, headers={"X-API-Key": TEST_API_KEY})

    assert first.status_code == 200
    assert second.status_code == 200
    assert download_calls == 1
    assert load_calls == 1
