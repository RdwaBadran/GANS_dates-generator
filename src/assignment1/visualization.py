"""Plotting helpers for reconstructions, losses, latent space, and generation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from matplotlib.lines import Line2D


def _save_or_show(output_path: Path | None) -> None:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight")
    plt.show()
    plt.close()


def plot_training_history(history, title: str, output_path: Path | None = None) -> None:
    plt.figure(figsize=(10, 4))
    for metric_name, values in history.history.items():
        plt.plot(values, label=metric_name)

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss / Metric")
    plt.legend()
    plt.grid(alpha=0.3)
    _save_or_show(output_path)


def plot_reconstructions(
    model,
    dataset,
    title: str,
    num_images: int = 8,
    output_path: Path | None = None,
) -> None:
    images, _ = next(iter(dataset))
    images = images[:num_images]
    reconstructions = model.predict(images, verbose=0)

    plt.figure(figsize=(2 * num_images, 4))
    for index in range(num_images):
        ax = plt.subplot(2, num_images, index + 1)
        ax.imshow(images[index].squeeze(), cmap="gray")
        ax.axis("off")
        if index == 0:
            ax.set_title("Original")

        ax = plt.subplot(2, num_images, index + 1 + num_images)
        ax.imshow(reconstructions[index].squeeze(), cmap="gray")
        ax.axis("off")
        if index == 0:
            ax.set_title("Reconstruction")

    plt.suptitle(title)
    _save_or_show(output_path)


def plot_denoising_results(
    model,
    raw_dataset,
    noise_factor: float,
    title: str,
    num_images: int = 8,
    output_path: Path | None = None,
) -> None:
    images, _ = next(iter(raw_dataset))
    images = images[:num_images]
    noise = np.random.normal(loc=0.0, scale=1.0, size=images.shape)
    noisy_images = np.clip(images.numpy() + noise_factor * noise, 0.0, 1.0)
    denoised_images = model.predict(noisy_images, verbose=0)

    plt.figure(figsize=(2 * num_images, 6))
    for index in range(num_images):
        ax = plt.subplot(3, num_images, index + 1)
        ax.imshow(images[index].numpy().squeeze(), cmap="gray")
        ax.axis("off")
        if index == 0:
            ax.set_title("Clean")

        ax = plt.subplot(3, num_images, index + 1 + num_images)
        ax.imshow(noisy_images[index].squeeze(), cmap="gray")
        ax.axis("off")
        if index == 0:
            ax.set_title("Noisy")

        ax = plt.subplot(3, num_images, index + 1 + 2 * num_images)
        ax.imshow(denoised_images[index].squeeze(), cmap="gray")
        ax.axis("off")
        if index == 0:
            ax.set_title("Output")

    plt.suptitle(title)
    _save_or_show(output_path)


def plot_latent_space(
    encoder,
    dataset,
    class_names: list[str],
    title: str,
    is_vae: bool = False,
    max_batches: int = 10,
    output_path: Path | None = None,
) -> None:
    latents: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    for batch_index, (images, batch_labels) in enumerate(dataset):
        if batch_index >= max_batches:
            break

        encoded = encoder.predict(images, verbose=0)
        if is_vae:
            encoded = encoded[0]

        latents.append(np.asarray(encoded))
        labels.append(np.asarray(batch_labels))

    latent_array = np.concatenate(latents, axis=0)
    label_array = np.concatenate(labels, axis=0)

    if latent_array.shape[1] > 2:
        latent_array = PCA(n_components=2).fit_transform(latent_array)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        latent_array[:, 0],
        latent_array[:, 1],
        c=label_array,
        cmap="tab10",
        alpha=0.75,
    )
    unique_labels = np.unique(label_array)
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=scatter.cmap(scatter.norm(label)),
            markeredgecolor="none",
            label=class_names[int(label)],
        )
        for label in unique_labels
    ]
    plt.legend(
        handles=legend_handles,
        title="Class",
        bbox_to_anchor=(1.04, 1),
        loc="upper left",
    )
    plt.title(title)
    plt.xlabel("Latent component 1")
    plt.ylabel("Latent component 2")
    plt.grid(alpha=0.3)
    _save_or_show(output_path)


def plot_generated_samples(
    decoder,
    latent_dim: int,
    title: str,
    num_images: int = 8,
    output_path: Path | None = None,
) -> None:
    latent_samples = np.random.normal(size=(num_images, latent_dim))
    generated_images = decoder.predict(latent_samples, verbose=0)

    plt.figure(figsize=(2 * num_images, 2.5))
    for index in range(num_images):
        ax = plt.subplot(1, num_images, index + 1)
        ax.imshow(generated_images[index].squeeze(), cmap="gray")
        ax.axis("off")
    plt.suptitle(title)
    _save_or_show(output_path)
