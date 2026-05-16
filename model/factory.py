"""Factory and checkpoint helpers for training and inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import CONDITION_DIM, DATE_VECTOR_DIM, MODEL_NAMES, TrainConfig
from .models import (
    ConditionalDiffusionModel,
    ConditionalDiscriminator,
    ConditionalGenerator,
    ConditionalMDN,
    ConditionalVAE,
)


def build_bundle(config: TrainConfig) -> dict[str, tf.keras.Model]:
    """Instantiate the model objects for a given model name."""

    if config.model_name == "cvae":
        return {"model": ConditionalVAE(hidden_dim=config.hidden_dim, latent_dim=config.latent_dim)}
    if config.model_name == "cgan":
        return {
            "generator": ConditionalGenerator(hidden_dim=config.hidden_dim, noise_dim=config.noise_dim),
            "discriminator": ConditionalDiscriminator(hidden_dim=config.hidden_dim),
        }
    if config.model_name == "mdn":
        return {"model": ConditionalMDN(hidden_dim=config.hidden_dim, num_components=config.num_components)}
    if config.model_name == "diffusion":
        return {
            "model": ConditionalDiffusionModel(
                hidden_dim=config.hidden_dim,
                diffusion_steps=config.diffusion_steps,
            )
        }
    raise ValueError(f"Unknown model name: {config.model_name}. Expected one of {MODEL_NAMES}.")


def warm_up_bundle(bundle: dict[str, tf.keras.Model], config: TrainConfig) -> None:
    """Build lazy Keras variables before loading weights."""

    dummy_conditions = tf.zeros((2, CONDITION_DIM), dtype=tf.float32)
    dummy_targets = tf.zeros((2, DATE_VECTOR_DIM), dtype=tf.float32)
    if config.model_name == "cvae":
        bundle["model"]((dummy_conditions, dummy_targets), training=False)
    elif config.model_name == "cgan":
        dummy_noise = tf.zeros((2, config.noise_dim), dtype=tf.float32)
        bundle["generator"](dummy_conditions, dummy_noise)
        bundle["discriminator"](dummy_conditions, dummy_targets)
    elif config.model_name == "mdn":
        bundle["model"](dummy_conditions)
    elif config.model_name == "diffusion":
        dummy_timesteps = tf.zeros((2,), dtype=tf.int32)
        bundle["model"](dummy_conditions, dummy_targets, dummy_timesteps)


def save_config(config: TrainConfig) -> None:
    """Persist the training config next to the checkpoints."""

    config.run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": config.model_name,
        "epochs": config.epochs,
        "learning_rate": config.learning_rate,
        "batch_size": config.batch_size,
        "hidden_dim": config.hidden_dim,
        "latent_dim": config.latent_dim,
        "noise_dim": config.noise_dim,
        "num_components": config.num_components,
        "diffusion_steps": config.diffusion_steps,
        "gradient_clip_norm": config.gradient_clip_norm,
        "kl_weight": config.kl_weight,
        "adversarial_label_smoothing": config.adversarial_label_smoothing,
        "weights_root": str(config.weights_root),
        "sample_count": config.sample_count,
        "seed": config.seed,
    }
    (config.run_dir / "config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_saved_config(model_name: str, weights_root: Path) -> TrainConfig:
    """Load a saved config if it exists, otherwise fall back to defaults."""

    run_dir = weights_root / model_name
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return TrainConfig(model_name=model_name, weights_root=weights_root)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return TrainConfig(
        model_name=payload["model_name"],
        epochs=payload.get("epochs", 100),
        learning_rate=payload.get("learning_rate", 1e-3),
        batch_size=payload.get("batch_size", 128),
        hidden_dim=payload.get("hidden_dim", 128),
        latent_dim=payload.get("latent_dim", 16),
        noise_dim=payload.get("noise_dim", 16),
        num_components=payload.get("num_components", 5),
        diffusion_steps=payload.get("diffusion_steps", 50),
        gradient_clip_norm=payload.get("gradient_clip_norm", 5.0),
        kl_weight=payload.get("kl_weight", 0.05),
        adversarial_label_smoothing=payload.get("adversarial_label_smoothing", 0.9),
        weights_root=weights_root,
        sample_count=payload.get("sample_count", 8),
        seed=payload.get("seed", 42),
    )


def save_bundle(bundle: dict[str, tf.keras.Model], config: TrainConfig) -> None:
    """Save trained weights using model-specific filenames."""

    config.run_dir.mkdir(parents=True, exist_ok=True)
    if config.model_name == "cgan":
        bundle["generator"].save_weights(config.run_dir / "generator.weights.h5")
        bundle["discriminator"].save_weights(config.run_dir / "discriminator.weights.h5")
    else:
        bundle["model"].save_weights(config.run_dir / "best.weights.h5")


def load_bundle(model_name: str, weights_root: Path) -> tuple[dict[str, tf.keras.Model], TrainConfig]:
    """Instantiate a model bundle and load checkpoint weights if present."""

    config = load_saved_config(model_name, weights_root)
    bundle = build_bundle(config)
    warm_up_bundle(bundle, config)
    if model_name == "cgan":
        generator_path = config.run_dir / "generator.weights.h5"
        discriminator_path = config.run_dir / "discriminator.weights.h5"
        if generator_path.exists():
            bundle["generator"].load_weights(generator_path)
        if discriminator_path.exists():
            bundle["discriminator"].load_weights(discriminator_path)
    else:
        weight_path = config.run_dir / "best.weights.h5"
        if weight_path.exists():
            bundle["model"].load_weights(weight_path)
    return bundle, config


def sample_vectors(
    model_name: str,
    bundle: dict[str, tf.keras.Model],
    condition_matrix: np.ndarray,
    sample_count: int,
    seed: int,
) -> np.ndarray:
    """Sample one or more raw date vectors from a trained generator."""

    tf.random.set_seed(seed)
    conditions = tf.convert_to_tensor(condition_matrix, dtype=tf.float32)
    if model_name == "cvae":
        samples = bundle["model"].sample(conditions, num_samples=sample_count)
    elif model_name == "cgan":
        samples = bundle["generator"].sample(conditions, num_samples=sample_count)
    elif model_name == "mdn":
        samples = bundle["model"].sample(conditions, num_samples=sample_count)
    elif model_name == "diffusion":
        samples = bundle["model"].sample(conditions, num_samples=sample_count)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    return samples.numpy()
