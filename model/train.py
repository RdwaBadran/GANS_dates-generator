"""Command-line training entrypoint for the dates generator models."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import MODEL_NAMES, DataConfig, TrainConfig
from model.data import load_training_data
from model.training import train_model


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Train a conditional date generator.")
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--data", default="data/data.txt", help="Path to the labeled data file.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--noise-dim", type=int, default=16)
    parser.add_argument("--num-components", type=int, default=5)
    parser.add_argument("--diffusion-steps", type=int, default=50)
    parser.add_argument("--kl-weight", type=float, default=0.05)
    parser.add_argument("--weights-root", default="model/weights")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Run the selected training job."""

    args = parse_args()
    data_config = DataConfig(
        data_path=Path(args.data),
        batch_size=args.batch_size,
        seed=args.seed,
    )
    train_config = TrainConfig(
        model_name=args.model,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        noise_dim=args.noise_dim,
        num_components=args.num_components,
        diffusion_steps=args.diffusion_steps,
        kl_weight=args.kl_weight,
        weights_root=Path(args.weights_root),
        seed=args.seed,
    )

    train_split, val_split, test_split = load_training_data(data_config)
    del test_split
    history = train_model(train_split, val_split, train_config)
    final_metrics = {name: values[-1] for name, values in history.items() if values}
    print(f"Finished training {args.model}. Final metrics: {final_metrics}")


if __name__ == "__main__":
    main()
