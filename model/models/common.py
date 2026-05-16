"""Small shared building blocks for the model architectures."""

from __future__ import annotations

import tensorflow as tf


def make_mlp(
    output_dim: int,
    hidden_dim: int,
    depth: int = 2,
    output_activation: str | None = None,
) -> tf.keras.Sequential:
    """Create a compact multilayer perceptron."""

    layers: list[tf.keras.layers.Layer] = []
    for _ in range(depth):
        layers.append(tf.keras.layers.Dense(hidden_dim, activation="relu"))
    layers.append(tf.keras.layers.Dense(output_dim, activation=output_activation))
    return tf.keras.Sequential(layers)
