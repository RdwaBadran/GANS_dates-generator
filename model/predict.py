"""Assignment-required inference entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.data import load_condition_file
from model.date_utils import DateUniverse, condition_to_vector, date_to_vector, render_prediction_line


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for prediction."""

    parser = argparse.ArgumentParser(description="Generate dates from condition lines.")
    parser.add_argument("-i", "--input", required=True, help="Path to the input conditions file.")
    parser.add_argument("-o", "--output", required=True, help="Path to the output predictions file.")
    parser.add_argument("--model", default="mdn", choices=("cvae", "cgan", "mdn", "diffusion"))
    parser.add_argument("--weights-dir", default="model/weights")
    parser.add_argument("--samples-per-condition", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _weights_exist(model_name: str, weights_root: Path) -> bool:
    run_dir = weights_root / model_name
    if model_name == "cgan":
        return (run_dir / "generator.weights.h5").exists()
    return (run_dir / "best.weights.h5").exists()


def choose_projected_date(
    condition,
    raw_samples: np.ndarray,
    universe: DateUniverse,
) -> tuple:
    """Project several raw samples and keep the least-distorted valid date."""

    best_date = None
    best_distance = float("inf")
    for sample in raw_samples:
        projected = universe.nearest_valid_date(condition, sample)
        distance = float(np.linalg.norm(sample - date_to_vector(projected)))
        if distance < best_distance:
            best_distance = distance
            best_date = projected
    assert best_date is not None
    return best_date, best_distance


def main() -> None:
    """Load a trained generator and write assignment-format predictions."""

    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    weights_root = Path(args.weights_dir)

    conditions = load_condition_file(input_path)
    condition_matrix = np.asarray([condition_to_vector(condition) for condition in conditions], dtype=np.float32)
    universe = DateUniverse()
    rng = np.random.default_rng(args.seed)

    if _weights_exist(args.model, weights_root):
        from model.factory import load_bundle, sample_vectors

        bundle, _ = load_bundle(args.model, weights_root)
        samples = sample_vectors(
            model_name=args.model,
            bundle=bundle,
            condition_matrix=condition_matrix,
            sample_count=args.samples_per_condition,
            seed=args.seed,
        )
        predictions = [
            choose_projected_date(condition, raw_samples, universe)[0]
            for condition, raw_samples in zip(conditions, samples)
        ]
    else:
        predictions = [universe.random_valid_date(condition, rng) for condition in conditions]

    lines = [render_prediction_line(condition, predicted_date) for condition, predicted_date in zip(conditions, predictions)]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} predictions to {output_path}")


if __name__ == "__main__":
    main()
