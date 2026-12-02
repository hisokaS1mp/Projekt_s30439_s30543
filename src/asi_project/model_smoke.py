from typing import Any, TypedDict

import pandas as pd

from asi_project.config import get_contract, load_project_config
from asi_project.data import load_dataset
from asi_project.inference import Prediction, predict_rows
from asi_project.model_artifact import download_production_model
from asi_project.model_package import load_model_package

SMOKE_ROWS = 5


class SmokeResult(TypedDict):
    artifact: str
    digest: str
    predictions: list[Prediction]


def _predict_rows(
    model: Any, sample: pd.DataFrame, metadata: dict[str, Any], version: str
) -> list[Prediction]:
    if len(sample) < SMOKE_ROWS:
        raise ValueError(f"Próbka do smoke testu musi mieć co najmniej {SMOKE_ROWS} wierszy.")
    return predict_rows(model, sample.head(SMOKE_ROWS), metadata, version)


def smoke_production_model(*, entity: str) -> SmokeResult:
    config = load_project_config()
    sample = load_dataset(config, get_contract(config), mode="sample")
    with download_production_model(entity=entity) as artifact:
        model, metadata = load_model_package(artifact.path)
        predictions = _predict_rows(model, sample, metadata, artifact.version)

    return {
        "artifact": artifact.name,
        "digest": artifact.digest,
        "predictions": predictions,
    }
