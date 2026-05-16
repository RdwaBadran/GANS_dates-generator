"""Conditional denoising diffusion model over the date vector space."""

from __future__ import annotations

import tensorflow as tf

from ..config import DATE_VECTOR_DIM
from .common import make_mlp


class ConditionalDiffusionModel(tf.keras.Model):
    """Noise predictor used inside a small DDPM-style sampler."""

    def __init__(self, hidden_dim: int, diffusion_steps: int) -> None:
        super().__init__()
        self.diffusion_steps = diffusion_steps
        self.body = make_mlp(DATE_VECTOR_DIM, hidden_dim)
        self.betas = tf.linspace(1e-4, 0.02, diffusion_steps)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = tf.math.cumprod(self.alphas)

    def call(self, conditions: tf.Tensor, noisy_targets: tf.Tensor, timesteps: tf.Tensor) -> tf.Tensor:
        normalized_t = tf.cast(tf.expand_dims(timesteps, axis=-1), tf.float32) / float(self.diffusion_steps)
        x = tf.concat([conditions, noisy_targets, normalized_t], axis=-1)
        return self.body(x)

    def q_sample(self, clean_targets: tf.Tensor, timesteps: tf.Tensor, noise: tf.Tensor) -> tf.Tensor:
        alpha_bar = tf.gather(self.alpha_bars, timesteps)
        alpha_bar = tf.expand_dims(alpha_bar, axis=-1)
        return tf.sqrt(alpha_bar) * clean_targets + tf.sqrt(1.0 - alpha_bar) * noise

    def sample(self, conditions: tf.Tensor, num_samples: int) -> tf.Tensor:
        repeats = tf.repeat(conditions, repeats=num_samples, axis=0)
        current = tf.random.normal((tf.shape(repeats)[0], DATE_VECTOR_DIM))
        for step in reversed(range(self.diffusion_steps)):
            timestep = tf.fill([tf.shape(repeats)[0]], step)
            predicted_noise = self(repeats, current, timestep)
            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            beta = self.betas[step]
            current = (1.0 / tf.sqrt(alpha)) * (
                current - ((1.0 - alpha) / tf.sqrt(1.0 - alpha_bar)) * predicted_noise
            )
            if step > 0:
                current += tf.sqrt(beta) * tf.random.normal(tf.shape(current))
        clipped = tf.clip_by_value(current, 0.0, 1.0)
        return tf.reshape(clipped, (tf.shape(conditions)[0], num_samples, DATE_VECTOR_DIM))
