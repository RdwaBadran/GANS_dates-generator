"""Conditional mixture density network for stochastic date generation."""

from __future__ import annotations

import tensorflow as tf

from ..config import DATE_VECTOR_DIM
from .common import make_mlp


class ConditionalMDN(tf.keras.Model):
    """Mixture density model over the normalized date vector."""

    def __init__(self, hidden_dim: int, num_components: int) -> None:
        super().__init__()
        self.num_components = num_components
        self.body = make_mlp(hidden_dim, hidden_dim)
        self.logits_layer = tf.keras.layers.Dense(num_components)
        self.means_layer = tf.keras.layers.Dense(num_components * DATE_VECTOR_DIM)
        self.log_scales_layer = tf.keras.layers.Dense(num_components * DATE_VECTOR_DIM)

    def call(self, conditions: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        hidden = self.body(conditions)
        logits = self.logits_layer(hidden)
        means = tf.reshape(
            self.means_layer(hidden),
            (-1, self.num_components, DATE_VECTOR_DIM),
        )
        log_scales = tf.reshape(
            self.log_scales_layer(hidden),
            (-1, self.num_components, DATE_VECTOR_DIM),
        )
        log_scales = tf.clip_by_value(log_scales, -5.0, 2.0)
        return logits, means, log_scales

    def negative_log_likelihood(self, conditions: tf.Tensor, targets: tf.Tensor) -> tf.Tensor:
        logits, means, log_scales = self(conditions)
        expanded_targets = tf.expand_dims(targets, axis=1)
        inv_scales = tf.exp(-log_scales)
        centered = (expanded_targets - means) * inv_scales
        log_probs = -0.5 * (
            tf.reduce_sum(tf.square(centered), axis=-1)
            + 2.0 * tf.reduce_sum(log_scales, axis=-1)
            + DATE_VECTOR_DIM * tf.math.log(2.0 * tf.constant(3.141592653589793, tf.float32))
        )
        mixture_log_probs = tf.nn.log_softmax(logits, axis=-1) + log_probs
        return -tf.reduce_mean(tf.reduce_logsumexp(mixture_log_probs, axis=-1))

    def sample(self, conditions: tf.Tensor, num_samples: int) -> tf.Tensor:
        logits, means, log_scales = self(conditions)
        mixture = tf.random.categorical(logits, num_samples=num_samples)
        batch_size = tf.shape(conditions)[0]
        batch_indices = tf.tile(tf.range(batch_size)[:, None], [1, num_samples])
        gather_indices = tf.stack([batch_indices, mixture], axis=-1)
        selected_means = tf.gather_nd(means, gather_indices)
        selected_scales = tf.exp(tf.gather_nd(log_scales, gather_indices))
        noise = tf.random.normal(tf.shape(selected_means))
        samples = selected_means + selected_scales * noise
        return tf.clip_by_value(samples, 0.0, 1.0)
