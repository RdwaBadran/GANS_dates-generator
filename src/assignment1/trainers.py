"""Training orchestration for autoencoder experiments."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from assignment1.config import DatasetConfig, TrainingConfig
from assignment1.data import (
    build_datasets,
    images_only_dataset,
    to_autoencoder_dataset,
    to_denoising_dataset,
)
from assignment1.models import build_autoencoder, build_vae


def _build_callbacks(artifact_dir: Path, model_name: str) -> list[keras.callbacks.Callback]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(artifact_dir / f"{model_name}.weights.h5"),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
        ),
    ]


def prepare_training_data(
    dataset_config: DatasetConfig,
    training_config: TrainingConfig,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Create raw and model-ready datasets for training and analysis."""

    train_raw, val_raw, class_names = build_datasets(dataset_config)
    if training_config.denoising:
        ae_train = to_denoising_dataset(
            train_raw,
            noise_factor=dataset_config.noise_factor,
            seed=dataset_config.seed,
        )
        ae_val = to_denoising_dataset(
            val_raw,
            noise_factor=dataset_config.noise_factor,
            seed=dataset_config.seed + 1,
        )
    else:
        ae_train = to_autoencoder_dataset(train_raw)
        ae_val = to_autoencoder_dataset(val_raw)

    vae_train = images_only_dataset(train_raw)
    vae_val = images_only_dataset(val_raw)
    return ae_train, ae_val, vae_train, vae_val, class_names


def train_autoencoder(
    dataset_config: DatasetConfig,
    training_config: TrainingConfig,
) -> tuple[keras.Model, keras.Model, keras.Model, keras.callbacks.History, list[str]]:
    """Build and train the AE model."""

    ae_train, ae_val, _, _, class_names = prepare_training_data(
        dataset_config,
        training_config,
    )
    autoencoder, encoder, decoder = build_autoencoder(
        input_shape=(*dataset_config.image_size, 1),
        latent_dim=training_config.latent_dim,
    )
    autoencoder.compile(
        optimizer=keras.optimizers.Adam(learning_rate=training_config.learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.MeanSquaredError(name="mse")],
    )

    history = autoencoder.fit(
        ae_train,
        validation_data=ae_val,
        epochs=training_config.epochs,
        callbacks=_build_callbacks(training_config.artifact_dir, "autoencoder"),
        verbose=1,
    )
    return autoencoder, encoder, decoder, history, class_names


def train_vae(
    dataset_config: DatasetConfig,
    training_config: TrainingConfig,
) -> tuple[keras.Model, keras.Model, keras.Model, keras.callbacks.History, list[str]]:
    """Build and train the VAE model."""

    _, _, vae_train, vae_val, class_names = prepare_training_data(
        dataset_config,
        training_config,
    )
    vae, encoder, decoder = build_vae(
        input_shape=(*dataset_config.image_size, 1),
        latent_dim=training_config.latent_dim,
    )
    vae.compile(optimizer=keras.optimizers.Adam(learning_rate=training_config.learning_rate))

    history = vae.fit(
        vae_train,
        validation_data=vae_val,
        epochs=training_config.epochs,
        callbacks=_build_callbacks(training_config.artifact_dir, "vae"),
        verbose=1,
    )
    return vae, encoder, decoder, history, class_names

