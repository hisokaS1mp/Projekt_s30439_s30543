import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hmac import compare_digest
from time import perf_counter
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from asi_project.api.repository import PredictionRepository, open_repository
from asi_project.api.schemas import HealthResponse, PredictionRequest, PredictionResponse
from asi_project.api.settings import Settings
from asi_project.inference import predict_rows
from asi_project.model_artifact import download_production_model
from asi_project.model_package import load_model_package

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

logger = logging.getLogger("asi_project.api")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


def _log_prediction(result: PredictionResponse, persistence: str, latency_ms: float) -> None:
    log_entry = {
        "severity": "INFO",
        "event": "prediction",
        "timestamp": datetime.now(UTC).isoformat(),
        "model_version": result.model_version,
        "persistence": persistence,
        "label": result.label,
        "positive_probability": result.positive_probability,
        "latency_ms": round(latency_ms, 2),
    }
    logger.info(json.dumps(log_entry))


@dataclass(frozen=True)
class Runtime:
    settings: Settings
    model: Any
    metadata: dict[str, Any]
    model_version: str
    repository: PredictionRepository


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[dict[str, Runtime]]:
    settings = Settings()
    wandb_key = settings.wandb_api_key
    with download_production_model(
        entity=settings.wandb_entity,
        api_key=wandb_key.get_secret_value() if wandb_key else None,
    ) as artifact:
        model, metadata = load_model_package(artifact.path)
        if set(metadata["features"]) != set(PredictionRequest.model_fields):
            raise ValueError("Cechy modelu produkcyjnego nie są zgodne ze schematem /predict.")
        if not artifact.version:
            raise ValueError("Artefakt produkcyjny nie ma wersji.")

        with open_repository(
            settings.persistence_mode, settings.database_url.get_secret_value()
        ) as repository:
            yield {"runtime": Runtime(settings, model, metadata, artifact.version, repository)}


async def require_api_key(
    request: Request,
    supplied_key: Annotated[str | None, Depends(api_key_header)],
) -> None:
    runtime: Runtime = request.state.runtime
    expected_key = runtime.settings.api_key.get_secret_value()
    if supplied_key is None or not compare_digest(supplied_key.encode(), expected_key.encode()):
        raise HTTPException(
            status_code=401,
            detail="Niepoprawny klucz API.",
            headers={"WWW-Authenticate": "APIKey"},
        )


app = FastAPI(title="ASI — usługa predykcji", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
    # Nie zwracaj wartości wejściowych, które mogą nie dać się zakodować w JSON (np. inf).
    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {"loc": issue["loc"], "msg": issue["msg"], "type": issue["type"]}
                for issue in error.errors()
            ]
        },
    )


@app.get("/healthz")
def healthz(request: Request) -> HealthResponse:
    runtime: Runtime = request.state.runtime
    return HealthResponse(
        model_version=runtime.model_version,
        persistence=runtime.settings.persistence_mode,
    )


@app.post(
    "/predict",
    dependencies=[Depends(require_api_key)],
    responses={401: {"description": "Brak poprawnego klucza API"}},
)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    started_at = perf_counter()
    runtime: Runtime = request.state.runtime
    record = payload.model_dump()
    predictions = predict_rows(
        runtime.model, pd.DataFrame([record]), runtime.metadata, runtime.model_version
    )
    result = PredictionResponse.model_validate(predictions[0])
    runtime.repository.save(record, result)
    _log_prediction(
        result=result,
        persistence=runtime.settings.persistence_mode,
        latency_ms=(perf_counter() - started_at) * 1000,
    )
    return result
