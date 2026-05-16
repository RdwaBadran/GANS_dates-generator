"""Conditional GAN components for date-vector generation."""

from __future__ import annotations

import tensorflow as tf

from ..config import DATE_VECTOR_DIM
from .common import make_mlp


class ConditionalGenerator(tf.keras.Model):
    """Generator that maps noise and conditions to date vectors."""

    def __init__(self, hidden_dim: int, noise_dim: int) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.body = make_mlp(DATE_VECTOR_DIM, hidden_dim, output_activation="sigmoid")

    def call(self, conditions: tf.Tensor, noise: tf.Tensor) -> tf.Tensor:
        x = tf.concat([conditions, noise], axis=-1)
        return self.body(x)

    def sample(self, conditions: tf.Tensor, num_samples: int) -> tf.Tensor:
        repeats = tf.repeat(conditions, repeats=num_samples, axis=0)
        noise = tf.random.normal((tf.shape(repeats)[0], self.noise_dim))
        samples = self(repeats, noise)
        return tf.reshape(samples, (tf.shape(conditions)[0], num_samples, DATE_VECTOR_DIM))


class ConditionalDiscriminator(tf.keras.Model):
    """Discriminator that scores a date vector conditioned on the input constraints."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.body = make_mlp(1, hidden_dim, output_activation=None)

    def call(self, conditions: tf.Tensor, targets: tf.Tensor) -> tf.Tensor:
        x = tf.concat([conditions, targets], axis=-1)
        return self.body(x)
