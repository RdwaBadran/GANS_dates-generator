"""Manual TensorFlow training loops for all four date generators."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .config import TrainConfig
from .data import DatasetSplit, make_tf_dataset
from .factory import build_bundle, save_bundle, save_config


def _apply_gradients(
    optimizer: tf.keras.optimizers.Optimizer,
    tape: tf.GradientTape,
    loss: tf.Tensor,
    variables: list[tf.Variable],
    clip_norm: float,
) -> None:
    gradients = tape.gradient(loss, variables)
    gradients, _ = tf.clip_by_global_norm(gradients, clip_norm)
    optimizer.apply_gradients(zip(gradients, variables))


def _mean_history(history: dict[str, list[float]], key: str, value: float) -> None:
    history.setdefault(key, []).append(float(value))


def _save_history(history: dict[str, list[float]], config: TrainConfig) -> None:
    config.run_dir.mkdir(parents=True, exist_ok=True)
    history_path = config.run_dir / "history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_history(history, config.run_dir / "loss.png", title=f"{config.model_name.upper()} losses")


def plot_history(history: dict[str, list[float]], output_path: Path, title: str) -> None:
    """Save a simple training-vs-validation loss curve."""

    plt.figure(figsize=(7, 4))
    for key, values in history.items():
        plt.plot(values, label=key)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _prepare_datasets(
    train_split: DatasetSplit,
    val_split: DatasetSplit,
    config: TrainConfig,
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    train_dataset = make_tf_dataset(train_split, batch_size=config.batch_size, shuffle=True, seed=config.seed)
    val_dataset = make_tf_dataset(val_split, batch_size=config.batch_size, shuffle=False, seed=config.seed)
    return train_dataset, val_dataset


def train_model(train_split: DatasetSplit, val_split: DatasetSplit, config: TrainConfig) -> dict[str, list[float]]:
    """Dispatch to the model-specific training loop."""

    tf.random.set_seed(config.seed)
    np.random.seed(config.seed)
    save_config(config)
    if config.model_name == "cvae":
        return train_cvae(train_split, val_split, config)
    if config.model_name == "cgan":
        return train_cgan(train_split, val_split, config)
    if config.model_name == "mdn":
        return train_mdn(train_split, val_split, config)
    if config.model_name == "diffusion":
        return train_diffusion(train_split, val_split, config)
    raise ValueError(f"Unsupported model: {config.model_name}")


def train_cvae(train_split: DatasetSplit, val_split: DatasetSplit, config: TrainConfig) -> dict[str, list[float]]:
    """Train the conditional VAE with a custom loop."""

    bundle = build_bundle(config)
    model = bundle["model"]
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)
    train_dataset, val_dataset = _prepare_datasets(train_split, val_split, config)
    best_val = float("inf")
    history: dict[str, list[float]] = {}

    for _epoch in range(config.epochs):
        train_losses: list[float] = []
        val_losses: list[float] = []
        for conditions, targets in train_dataset:
            with tf.GradientTape() as tape:
                reconstructions, mean, logvar = model((conditions, targets), training=True)
                recon_loss = tf.reduce_mean(tf.reduce_sum(tf.square(targets - reconstructions), axis=-1))
                kl_loss = tf.reduce_mean(
                    -0.5 * tf.reduce_sum(1.0 + logvar - tf.square(mean) - tf.exp(logvar), axis=-1)
                )
                total_loss = recon_loss + config.kl_weight * kl_loss
            _apply_gradients(optimizer, tape, total_loss, model.trainable_variables, config.gradient_clip_norm)
            train_losses.append(float(total_loss))
        for conditions, targets in val_dataset:
            reconstructions, mean, logvar = model((conditions, targets), training=False)
            recon_loss = tf.reduce_mean(tf.reduce_sum(tf.square(targets - reconstructions), axis=-1))
            kl_loss = tf.reduce_mean(
                -0.5 * tf.reduce_sum(1.0 + logvar - tf.square(mean) - tf.exp(logvar), axis=-1)
            )
            val_losses.append(float(recon_loss + config.kl_weight * kl_loss))

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        _mean_history(history, "train_loss", train_loss)
        _mean_history(history, "val_loss", val_loss)
        if val_loss < best_val:
            best_val = val_loss
            save_bundle(bundle, config)

    _save_history(history, config)
    return history


def train_mdn(train_split: DatasetSplit, val_split: DatasetSplit, config: TrainConfig) -> dict[str, list[float]]:
    """Train the mixture density network."""

    bundle = build_bundle(config)
    model = bundle["model"]
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)
    train_dataset, val_dataset = _prepare_datasets(train_split, val_split, config)
    best_val = float("inf")
    history: dict[str, list[float]] = {}

    for _epoch in range(config.epochs):
        train_losses: list[float] = []
        val_losses: list[float] = []
        for conditions, targets in train_dataset:
            with tf.GradientTape() as tape:
                loss = model.negative_log_likelihood(conditions, targets)
            _apply_gradients(optimizer, tape, loss, model.trainable_variables, config.gradient_clip_norm)
            train_losses.append(float(loss))
        for conditions, targets in val_dataset:
            val_losses.append(float(model.negative_log_likelihood(conditions, targets)))
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        _mean_history(history, "train_loss", train_loss)
        _mean_history(history, "val_loss", val_loss)
        if val_loss < best_val:
            best_val = val_loss
            save_bundle(bundle, config)

    _save_history(history, config)
    return history


def train_cgan(train_split: DatasetSplit, val_split: DatasetSplit, config: TrainConfig) -> dict[str, list[float]]:
    """Train the conditional GAN."""

    del val_split
    bundle = build_bundle(config)
    generator = bundle["generator"]
    discriminator = bundle["discriminator"]
    gen_optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate, beta_1=0.5)
    disc_optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate, beta_1=0.5)
    train_dataset = make_tf_dataset(train_split, batch_size=config.batch_size, shuffle=True, seed=config.seed)
    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    history: dict[str, list[float]] = {}

    for _epoch in range(config.epochs):
        gen_losses: list[float] = []
        disc_losses: list[float] = []
        for conditions, real_targets in train_dataset:
            batch_size = tf.shape(conditions)[0]
            noise = tf.random.normal((batch_size, config.noise_dim))
            with tf.GradientTape() as disc_tape, tf.GradientTape() as gen_tape:
                fake_targets = generator(conditions, noise)
                real_logits = discriminator(conditions, real_targets)
                fake_logits = discriminator(conditions, fake_targets)

                real_labels = tf.ones_like(real_logits) * config.adversarial_label_smoothing
                fake_labels = tf.zeros_like(fake_logits)

                disc_loss = bce(real_labels, real_logits) + bce(fake_labels, fake_logits)
                gen_loss = bce(tf.ones_like(fake_logits), fake_logits)

            _apply_gradients(
                disc_optimizer,
                disc_tape,
                disc_loss,
                discriminator.trainable_variables,
                config.gradient_clip_norm,
            )
            _apply_gradients(
                gen_optimizer,
                gen_tape,
                gen_loss,
                generator.trainable_variables,
                config.gradient_clip_norm,
            )
            gen_losses.append(float(gen_loss))
            disc_losses.append(float(disc_loss))

        _mean_history(history, "generator_loss", float(np.mean(gen_losses)))
        _mean_history(history, "discriminator_loss", float(np.mean(disc_losses)))
        save_bundle(bundle, config)

    _save_history(history, config)
    return history


def train_diffusion(train_split: DatasetSplit, val_split: DatasetSplit, config: TrainConfig) -> dict[str, list[float]]:
    """Train the conditional diffusion noise predictor."""

    bundle = build_bundle(config)
    model = bundle["model"]
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)
    train_dataset, val_dataset = _prepare_datasets(train_split, val_split, config)
    best_val = float("inf")
    history: dict[str, list[float]] = {}

    for _epoch in range(config.epochs):
        train_losses: list[float] = []
        val_losses: list[float] = []
        for conditions, targets in train_dataset:
            batch_size = tf.shape(conditions)[0]
            timesteps = tf.random.uniform(
                (batch_size,),
                minval=0,
                maxval=config.diffusion_steps,
                dtype=tf.int32,
            )
            noise = tf.random.normal(tf.shape(targets))
            noisy_targets = model.q_sample(targets, timesteps, noise)
            with tf.GradientTape() as tape:
                predicted_noise = model(conditions, noisy_targets, timesteps)
                loss = tf.reduce_mean(tf.reduce_sum(tf.square(noise - predicted_noise), axis=-1))
            _apply_gradients(optimizer, tape, loss, model.trainable_variables, config.gradient_clip_norm)
            train_losses.append(float(loss))

        for conditions, targets in val_dataset:
            batch_size = tf.shape(conditions)[0]
            timesteps = tf.random.uniform(
                (batch_size,),
                minval=0,
                maxval=config.diffusion_steps,
                dtype=tf.int32,
            )
            noise = tf.random.normal(tf.shape(targets))
            noisy_targets = model.q_sample(targets, timesteps, noise)
            predicted_noise = model(conditions, noisy_targets, timesteps)
            val_loss = tf.reduce_mean(tf.reduce_sum(tf.square(noise - predicted_noise), axis=-1))
            val_losses.append(float(val_loss))

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        _mean_history(history, "train_loss", train_loss)
        _mean_history(history, "val_loss", val_loss)
        if val_loss < best_val:
            best_val = val_loss
            save_bundle(bundle, config)

    _save_history(history, config)
    return history
