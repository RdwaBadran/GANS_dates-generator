"""TensorFlow data pipeline utilities for Medical MNIST."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf

from assignment1.config import DatasetConfig

AUTOTUNE = tf.data.AUTOTUNE
IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.bmp")


def discover_class_names(data_dir: Path) -> list[str]:
    """Return sorted class names from the dataset directory."""

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_names = sorted(
        entry.name for entry in data_dir.iterdir() if entry.is_dir()
    )
    if not class_names:
        raise ValueError(
            "No class directories were found in the dataset root. "
            "Point data_dir to the extracted Medical MNIST folder."
        )
    return class_names


def _collect_image_paths(data_dir: Path) -> list[str]:
    image_paths: list[str] = []
    for pattern in IMAGE_EXTENSIONS:
        image_paths.extend(str(path) for path in data_dir.glob(f"*/*/{pattern}"))
        image_paths.extend(str(path) for path in data_dir.glob(f"*/{pattern}"))

    unique_paths = sorted(set(image_paths))
    if not unique_paths:
        raise ValueError(
            "No image files were found below the dataset directory. "
            "Make sure the Kaggle dataset is extracted before training."
        )
    return unique_paths


def _build_label_lookup(class_names: list[str]) -> tf.lookup.StaticHashTable:
    keys = tf.constant(class_names)
    values = tf.constant(list(range(len(class_names))), dtype=tf.int32)
    initializer = tf.lookup.KeyValueTensorInitializer(keys, values)
    return tf.lookup.StaticHashTable(initializer, default_value=-1)


def _decode_image(file_path: tf.Tensor, image_size: tuple[int, int]) -> tf.Tensor:
    image_bytes = tf.io.read_file(file_path)
    image = tf.io.decode_image(
        image_bytes,
        channels=1,
        expand_animations=False,
    )
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32) / 255.0
    image.set_shape((image_size[0], image_size[1], 1))
    return image


def _extract_label(
    file_path: tf.Tensor,
    label_lookup: tf.lookup.StaticHashTable,
) -> tf.Tensor:
    normalized_path = tf.strings.regex_replace(file_path, r"\\", "/")
    parts = tf.strings.split(normalized_path, "/")
    class_name = parts[-2]
    return label_lookup.lookup(class_name)


def _prepare_example(
    file_path: tf.Tensor,
    label_lookup: tf.lookup.StaticHashTable,
    image_size: tuple[int, int],
) -> tuple[tf.Tensor, tf.Tensor]:
    image = _decode_image(file_path, image_size)
    label = _extract_label(file_path, label_lookup)
    return image, label


def build_datasets(
    config: DatasetConfig,
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Build train and validation datasets using tf.data."""

    class_names = discover_class_names(config.data_dir)
    image_paths = _collect_image_paths(config.data_dir)
    label_lookup = _build_label_lookup(class_names)

    dataset_size = len(image_paths)
    val_size = max(1, int(dataset_size * config.validation_split))
    train_size = dataset_size - val_size
    if train_size <= 0:
        raise ValueError("Validation split is too large for the dataset size.")

    path_dataset = tf.data.Dataset.from_tensor_slices(image_paths)
    path_dataset = path_dataset.shuffle(
        dataset_size,
        seed=config.seed,
        reshuffle_each_iteration=False,
    )

    train_paths = path_dataset.take(train_size)
    val_paths = path_dataset.skip(train_size)

    def mapper(file_path: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        return _prepare_example(file_path, label_lookup, config.image_size)

    train_ds = train_paths.map(mapper, num_parallel_calls=AUTOTUNE)
    val_ds = val_paths.map(mapper, num_parallel_calls=AUTOTUNE)

    train_ds = train_ds.shuffle(config.shuffle_buffer, seed=config.seed)
    train_ds = train_ds.batch(config.batch_size).prefetch(AUTOTUNE)
    val_ds = val_ds.batch(config.batch_size).prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names


def to_autoencoder_dataset(dataset: tf.data.Dataset) -> tf.data.Dataset:
    """Map `(image, label)` batches to `(image, image)` pairs."""

    return dataset.map(lambda images, _: (images, images), num_parallel_calls=AUTOTUNE)


def to_denoising_dataset(
    dataset: tf.data.Dataset,
    noise_factor: float,
    seed: int,
) -> tf.data.Dataset:
    """Map clean batches to noisy-input / clean-target pairs."""

    random_generator = tf.random.Generator.from_seed(seed)

    def mapper(images: tf.Tensor, _: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        noise = random_generator.normal(tf.shape(images), dtype=images.dtype)
        noisy_images = tf.clip_by_value(images + noise_factor * noise, 0.0, 1.0)
        return noisy_images, images

    return dataset.map(mapper, num_parallel_calls=AUTOTUNE)


def images_only_dataset(dataset: tf.data.Dataset) -> tf.data.Dataset:
    """Drop labels for models that manage their own losses internally."""

    return dataset.map(lambda images, _: images, num_parallel_calls=AUTOTUNE)
