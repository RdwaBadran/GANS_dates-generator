"""Conditional variational autoencoder for date-vector generation."""

from __future__ import annotations

import tensorflow as tf

from ..config import CONDITION_DIM, DATE_VECTOR_DIM
from .common import make_mlp


class ConditionalVAE(tf.keras.Model):
    """Small CVAE over the normalized 3D date representation."""

    def __init__(self, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder_body = make_mlp(hidden_dim, hidden_dim)
        self.mean_layer = tf.keras.layers.Dense(latent_dim)
        self.logvar_layer = tf.keras.layers.Dense(latent_dim)
        self.decoder_body = make_mlp(hidden_dim, hidden_dim)
        self.decoder_output = tf.keras.layers.Dense(DATE_VECTOR_DIM, activation="sigmoid")

    def encode(self, conditions: tf.Tensor, targets: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        x = tf.concat([conditions, targets], axis=-1)
        hidden = self.encoder_body(x)
        return self.mean_layer(hidden), self.logvar_layer(hidden)

    def reparameterize(self, mean: tf.Tensor, logvar: tf.Tensor) -> tf.Tensor:
        epsilon = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * logvar) * epsilon

    def decode(self, conditions: tf.Tensor, latent: tf.Tensor) -> tf.Tensor:
        x = tf.concat([conditions, latent], axis=-1)
        hidden = self.decoder_body(x)
        return self.decoder_output(hidden)

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor], training: bool = False) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        conditions, targets = inputs
        mean, logvar = self.encode(conditions, targets)
        latent = self.reparameterize(mean, logvar) if training else mean
        reconstruction = self.decode(conditions, latent)
        return reconstruction, mean, logvar

    def sample(self, conditions: tf.Tensor, num_samples: int) -> tf.Tensor:
        repeats = tf.repeat(conditions, repeats=num_samples, axis=0)
        latent = tf.random.normal((tf.shape(repeats)[0], self.latent_dim))
        samples = self.decode(repeats, latent)
        return tf.reshape(samples, (tf.shape(conditions)[0], num_samples, DATE_VECTOR_DIM))
