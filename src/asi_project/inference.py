from typing import Any, TypedDict

import numpy as np
import pandas as pd

from asi_project.data import normalize_input


class Prediction(TypedDict):
    label: int
    positive_probability: float
    model_version: str


def predict_rows(
    model: Any, rows: pd.DataFrame, metadata: dict[str, Any], version: str
) -> list[Prediction]:
    features = metadata["features"]
    missing = set(features) - set(rows.columns)
    if missing:
        raise ValueError(f"W danych brakuje cech: {', '.join(sorted(missing))}.")
    if not version:
        raise ValueError("W odpowiedzi musi znaleźć się wersja modelu.")

    X = normalize_input(rows.loc[:, features])
    positive_label = metadata["positive_class_label"]
    labels = np.asarray(model.predict(X))
    probabilities = model.predict_proba(X)
    classes = (
        list(probabilities.columns)
        if isinstance(probabilities, pd.DataFrame)
        else list(model.classes_)
    )
    probabilities = np.asarray(probabilities)
    if (
        len(classes) != 2
        or set(classes) != {0, 1}
        or positive_label not in classes
        or probabilities.shape != (len(rows), 2)
    ):
        raise ValueError("Nieprawidłowy schemat macierzy prawdopodobieństw modelu.")
    positive_probabilities = probabilities[:, classes.index(positive_label)]

    if labels.shape != (len(rows),) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Model nie zwrócił oczekiwanych etykiet binarnych.")
    if (
        positive_probabilities.dtype.kind not in "fiu"
        or not ((0 <= positive_probabilities) & (positive_probabilities <= 1)).all()
    ):
        raise ValueError("Prawdopodobieństwo klasy pozytywnej musi być liczbą z zakresu [0, 1].")

    return [
        {
            "label": int(label),
            "positive_probability": float(probability),
            "model_version": version,
        }
        for label, probability in zip(labels, positive_probabilities, strict=True)
    ]
