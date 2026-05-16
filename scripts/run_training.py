"""Command-line entrypoint for AE/VAE training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from assignment1.config import DatasetConfig, TrainingConfig
from assignment1.data import build_datasets
from assignment1.trainers import train_autoencoder, train_vae
from assignment1.visualization import (
    plot_denoising_results,
    plot_generated_samples,
    plot_latent_space,
    plot_reconstructions,
    plot_training_history,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AE or VAE on Medical MNIST.")
    parser.add_argument("--model", choices=("ae", "vae"), required=True)
    parser.add_argument("--data-dir", required=True, help="Path to extracted Medical MNIST.")
    parser.add_argument("--artifact-dir", default="models")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--denoising", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_config = DatasetConfig(
        data_dir=Path(args.data_dir),
        batch_size=args.batch_size,
    )
    training_config = TrainingConfig(
        latent_dim=args.latent_dim,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        denoising=args.denoising,
        artifact_dir=Path(args.artifact_dir),
    )

    raw_train, _, class_names = build_datasets(dataset_config)

    if args.model == "ae":
        model, encoder, _, history, _ = train_autoencoder(dataset_config, training_config)
        plot_training_history(
            history,
            title="Autoencoder Training History",
            output_path=training_config.artifact_dir / "ae_history.png",
        )
        plot_reconstructions(
            model,
            raw_train,
            title="Autoencoder Reconstructions",
            output_path=training_config.artifact_dir / "ae_reconstructions.png",
        )
        plot_latent_space(
            encoder,
            raw_train,
            class_names=class_names,
            title="AE Latent Space",
            output_path=training_config.artifact_dir / "ae_latent_space.png",
        )
        if training_config.denoising:
            plot_denoising_results(
                model,
                raw_train,
                noise_factor=dataset_config.noise_factor,
                title="Denoising Autoencoder Results",
                output_path=training_config.artifact_dir / "ae_denoising.png",
            )
    else:
        model, encoder, decoder, history, _ = train_vae(dataset_config, training_config)
        plot_training_history(
            history,
            title="VAE Training History",
            output_path=training_config.artifact_dir / "vae_history.png",
        )
        plot_reconstructions(
            model,
            raw_train,
            title="VAE Reconstructions",
            output_path=training_config.artifact_dir / "vae_reconstructions.png",
        )
        plot_latent_space(
            encoder,
            raw_train,
            class_names=class_names,
            title="VAE Latent Space",
            is_vae=True,
            output_path=training_config.artifact_dir / "vae_latent_space.png",
        )
        plot_generated_samples(
            decoder,
            latent_dim=training_config.latent_dim,
            title="VAE Generated Samples",
            output_path=training_config.artifact_dir / "vae_generated_samples.png",
        )


if __name__ == "__main__":
    main()
