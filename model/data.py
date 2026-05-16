"""Dataset loading and TensorFlow input pipeline utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import DataConfig
from .date_utils import Condition, Example, condition_to_vector, date_to_vector, parse_line


@dataclass(slots=True)
class DatasetSplit:
    """Structured NumPy arrays for a train/validation/test split."""

    conditions: np.ndarray
    targets: np.ndarray
    raw_conditions: list[Condition]
    raw_targets: list


def load_examples(data_path: Path) -> list[Example]:
    """Read and parse every labeled example from `data.txt`."""

    examples: list[Example] = []
    with data_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parsed = parse_line(line, expect_target=True)
            assert isinstance(parsed, Example)
            examples.append(parsed)
    if not examples:
        raise ValueError(f"No training samples found in {data_path}.")
    return examples


def encode_examples(examples: Sequence[Example]) -> tuple[np.ndarray, np.ndarray]:
    """Vectorize conditions and target dates."""

    condition_matrix = np.asarray(
        [condition_to_vector(example.condition) for example in examples],
        dtype=np.float32,
    )
    target_matrix = np.asarray(
        [date_to_vector(example.target_date) for example in examples],
        dtype=np.float32,
    )
    return condition_matrix, target_matrix


def split_examples(examples: Sequence[Example], config: DataConfig) -> tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
    """Create deterministic train/validation/test splits."""

    rng = np.random.default_rng(config.seed)
    indices = np.arange(len(examples))
    rng.shuffle(indices)
    shuffled = [examples[int(idx)] for idx in indices]
    total = len(shuffled)
    test_size = max(1, int(total * config.test_fraction))
    val_size = max(1, int(total * config.validation_fraction))
    train_size = total - val_size - test_size
    if train_size <= 0:
        raise ValueError("Dataset is too small for the requested split fractions.")

    train_examples = shuffled[:train_size]
    val_examples = shuffled[train_size : train_size + val_size]
    test_examples = shuffled[train_size + val_size :]

    return tuple(build_split(split) for split in (train_examples, val_examples, test_examples))


def build_split(examples: Sequence[Example]) -> DatasetSplit:
    """Package a sequence of examples into a split object."""

    conditions, targets = encode_examples(examples)
    return DatasetSplit(
        conditions=conditions,
        targets=targets,
        raw_conditions=[example.condition for example in examples],
        raw_targets=[example.target_date for example in examples],
    )


def make_tf_dataset(split: DatasetSplit, batch_size: int, shuffle: bool, seed: int):
    """Build a `tf.data.Dataset` from a dataset split."""

    import tensorflow as tf

    dataset = tf.data.Dataset.from_tensor_slices((split.conditions, split.targets))
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(split.conditions), seed=seed, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_training_data(config: DataConfig) -> tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
    """Load `data.txt` and return train/validation/test splits."""

    examples = load_examples(config.data_path)
    return split_examples(examples, config)


def load_condition_file(path: Path) -> list[Condition]:
    """Read input-only condition lines such as `example_input.txt`."""

    conditions: list[Condition] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parsed = parse_line(line, expect_target=False)
            assert isinstance(parsed, Condition)
            conditions.append(parsed)
    if not conditions:
        raise ValueError(f"No conditions found in {path}.")
    return conditions
