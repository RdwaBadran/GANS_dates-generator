"""Evaluation helpers for generated date predictions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .date_utils import Condition, condition_matches, date_to_vector


@dataclass(slots=True)
class EvaluationResult:
    """Compact evaluation summary."""

    satisfaction_rate: float
    mean_reference_distance: float
    unique_ratio: float
    exact_match_rate: float

    def to_dict(self) -> dict[str, float]:
        return {
            "satisfaction_rate": self.satisfaction_rate,
            "mean_reference_distance": self.mean_reference_distance,
            "unique_ratio": self.unique_ratio,
            "exact_match_rate": self.exact_match_rate,
        }


def evaluate_predictions(
    conditions: list[Condition],
    predictions: list[date],
    references: list[date],
) -> EvaluationResult:
    """Evaluate generated outputs using assignment-friendly metrics."""

    if not (len(conditions) == len(predictions) == len(references)):
        raise ValueError("Conditions, predictions, and references must be the same length.")

    satisfaction = np.mean(
        [condition_matches(condition, prediction) for condition, prediction in zip(conditions, predictions)]
    )
    distances = np.asarray(
        [
            float(np.linalg.norm(date_to_vector(prediction) - date_to_vector(reference)))
            for prediction, reference in zip(predictions, references)
        ],
        dtype=np.float32,
    )
    unique_ratio = len({prediction.isoformat() for prediction in predictions}) / len(predictions)
    exact_match_rate = np.mean([prediction == reference for prediction, reference in zip(predictions, references)])

    return EvaluationResult(
        satisfaction_rate=float(satisfaction),
        mean_reference_distance=float(np.mean(distances)),
        unique_ratio=float(unique_ratio),
        exact_match_rate=float(exact_match_rate),
    )
