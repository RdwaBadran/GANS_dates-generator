"""Configuration objects shared across the dates generator pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


CONDITION_DIM = 62
DATE_VECTOR_DIM = 3
DEFAULT_RANGE = (1800, 2200)
MODEL_NAMES = ("cvae", "cgan", "mdn", "diffusion")


@dataclass(slots=True)
class DataConfig:
    """Dataset and split parameters."""

    data_path: Path
    batch_size: int = 128
    validation_fraction: float = 0.1
    test_fraction: float = 0.1
    seed: int = 42
    min_year: int = DEFAULT_RANGE[0]
    max_year: int = DEFAULT_RANGE[1]


@dataclass(slots=True)
class TrainConfig:
    """Training hyperparameters shared across models."""

    model_name: str
    epochs: int = 100
    learning_rate: float = 1e-3
    batch_size: int = 128
    hidden_dim: int = 128
    latent_dim: int = 16
    noise_dim: int = 16
    num_components: int = 5
    diffusion_steps: int = 50
    gradient_clip_norm: float = 5.0
    kl_weight: float = 0.05
    adversarial_label_smoothing: float = 0.9
    weights_root: Path = Path("model/weights")
    sample_count: int = 8
    seed: int = 42

    @property
    def run_dir(self) -> Path:
        return self.weights_root / self.model_name


@dataclass(slots=True)
class PredictConfig:
    """Inference-time configuration."""

    model_name: str = "mdn"
    weights_root: Path = Path("model/weights")
    samples_per_condition: int = 16
    seed: int = 42
