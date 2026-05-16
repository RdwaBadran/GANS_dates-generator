"""Convolutional autoencoder architecture."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_autoencoder(
    input_shape: tuple[int, int, int] = (64, 64, 1),
    latent_dim: int = 16,
) -> tuple[keras.Model, keras.Model, keras.Model]:
    """Build a convolutional autoencoder and its encoder/decoder parts."""

    encoder_inputs = keras.Input(shape=input_shape, name="encoder_input")
    x = layers.Conv2D(32, 3, activation="relu", strides=2, padding="same")(encoder_inputs)
    x = layers.Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)
    x = layers.Conv2D(128, 3, activation="relu", strides=2, padding="same")(x)
    x = layers.Flatten()(x)
    latent = layers.Dense(latent_dim, name="latent_vector")(x)
    encoder = keras.Model(encoder_inputs, latent, name="ae_encoder")

    latent_inputs = keras.Input(shape=(latent_dim,), name="decoder_input")
    x = layers.Dense(8 * 8 * 128, activation="relu")(latent_inputs)
    x = layers.Reshape((8, 8, 128))(x)
    x = layers.Conv2DTranspose(128, 3, activation="relu", strides=2, padding="same")(x)
    x = layers.Conv2DTranspose(64, 3, activation="relu", strides=2, padding="same")(x)
    x = layers.Conv2DTranspose(32, 3, activation="relu", strides=2, padding="same")(x)
    decoder_outputs = layers.Conv2D(1, 3, activation="sigmoid", padding="same")(x)
    decoder = keras.Model(latent_inputs, decoder_outputs, name="ae_decoder")

    autoencoder_outputs = decoder(encoder(encoder_inputs))
    autoencoder = keras.Model(encoder_inputs, autoencoder_outputs, name="autoencoder")

    return autoencoder, encoder, decoder

