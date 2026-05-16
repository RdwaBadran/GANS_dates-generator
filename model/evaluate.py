"""Evaluation script for held-out date generation performance."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import DataConfig
from model.data import load_training_data
from model.date_utils import DateUniverse, condition_to_vector, date_to_vector
from model.factory import load_bundle, sample_vectors
from model.metrics import evaluate_predictions


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for evaluation."""

    parser = argparse.ArgumentParser(description="Evaluate a trained date generator.")
    parser.add_argument("--model", default="mdn", choices=("cvae", "cgan", "mdn", "diffusion"))
    parser.add_argument("--data", default="data/data.txt")
    parser.add_argument("--weights-dir", default="model/weights")
    parser.add_argument("--samples-per-condition", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Generate predictions for the test split and print evaluation metrics."""

    args = parse_args()
    data_config = DataConfig(data_path=Path(args.data), seed=args.seed)
    _, _, test_split = load_training_data(data_config)
    universe = DateUniverse()

    condition_matrix = np.asarray(
        [condition_to_vector(condition) for condition in test_split.raw_conditions],
        dtype=np.float32,
    )
    bundle, _ = load_bundle(args.model, Path(args.weights_dir))
    raw_samples = sample_vectors(
        model_name=args.model,
        bundle=bundle,
        condition_matrix=condition_matrix,
        sample_count=args.samples_per_condition,
        seed=args.seed,
    )
    predictions = []
    for condition, candidate_vectors in zip(test_split.raw_conditions, raw_samples):
        best_date = None
        best_distance = float("inf")
        for vector in candidate_vectors:
            projected = universe.nearest_valid_date(condition, vector)
            distance = float(np.linalg.norm(vector - date_to_vector(projected)))
            if distance < best_distance:
                best_distance = distance
                best_date = projected
        assert best_date is not None
        predictions.append(best_date)

    result = evaluate_predictions(
        conditions=test_split.raw_conditions,
        predictions=predictions,
        references=test_split.raw_targets,
    )
    for key, value in result.to_dict().items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
