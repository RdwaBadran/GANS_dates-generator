"""Configuration objects used across the assignment codebase."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class DatasetConfig:
    """Configuration for loading and preparing image datasets."""

    data_dir: Path
    image_size: tuple[int, int] = (64, 64)
    batch_size: int = 128
    validation_split: float = 0.2
    seed: int = 42
    shuffle_buffer: int = 4_096
    noise_factor: float = 0.25


@dataclass(slots=True)
class TrainingConfig:
    """Configuration shared by AE and VAE training loops."""

    latent_dim: int = 16
    learning_rate: float = 1e-3
    epochs: int = 30
    denoising: bool = False
    artifact_dir: Path = Path("models")
