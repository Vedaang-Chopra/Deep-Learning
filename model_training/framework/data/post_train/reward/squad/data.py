"""Dataset loading and split preparation for SQuAD reward-model experiments."""

import json
import logging
import random
from collections.abc import Mapping
from pathlib import Path

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset

logger = logging.getLogger(__name__)


def return_dataset(name: str) -> DatasetDict:
    """Load a Hugging Face dataset by name."""
    logger.info("Loading dataset %s", name)
    dataset = load_dataset(name)
    split_sizes = {key: len(value) for key, value in dataset.items()}
    logger.info("Loaded dataset splits: %s", split_sizes)
    return dataset


def prepare_dataset_split(
    dataset: DatasetDict,
    dev_fraction: float,
    seed: int,
) -> DatasetDict:
    """Split training examples by article title and keep validation as test data."""
    logger.info("Preparing title split with dev_fraction=%s, seed=%s", dev_fraction, seed)
    if not 0 < dev_fraction < 1:
        raise ValueError(f"dev_fraction must be between 0 and 1, got {dev_fraction}")

    missing = {"train", "validation"}.difference(dataset.keys())
    if missing:
        raise ValueError(f"Dataset is missing required splits: {sorted(missing)}")

    test_source = dataset["validation"]
    test_titles = set(test_source.unique("title"))
    titles = sorted(set(dataset["train"].unique("title")) - test_titles)
    dev_count = int(dev_fraction * len(titles))
    if dev_count == 0 or dev_count >= len(titles):
        raise ValueError(
            f"Cannot create a non-empty dev split from {len(titles)} available titles"
        )

    dev_titles = set(random.Random(seed).sample(titles, dev_count))
    train_titles = set(titles) - dev_titles
    train_source = dataset["train"].filter(lambda row: row["title"] in train_titles)
    dev_source = dataset["train"].filter(lambda row: row["title"] in dev_titles)
    sources = DatasetDict({
        "train_source": train_source,
        "dev_source": dev_source,
        "test_source": test_source,
    })
    source_sizes = {key: len(value) for key, value in sources.items()}
    logger.info("Prepared source sizes: %s", source_sizes)
    return sources


def balanced_subset(data: Dataset, size: int, seed: int) -> Dataset:
    """Return an equal-sized sample of answerable and unanswerable examples."""
    logger.info("Sampling %s balanced examples with seed=%s", size, seed)
    if size < 0 or size % 2:
        raise ValueError(f"size must be a non-negative even number, got {size}")

    answerable = data.filter(lambda row: bool(row["answers"]["text"]))
    unanswerable = data.filter(lambda row: not row["answers"]["text"])
    half = size // 2
    if len(answerable) < half or len(unanswerable) < half:
        raise ValueError(
            f"Cannot sample {size} balanced examples from {len(answerable)} answerable "
            f"and {len(unanswerable)} unanswerable examples"
        )

    subset = concatenate_datasets([
        answerable.shuffle(seed=seed).select(range(half)),
        unanswerable.shuffle(seed=seed).select(range(half)),
    ]).shuffle(seed=seed)
    logger.info("Created balanced subset with %s examples", len(subset))
    return subset


def save_split_manifest(splits: Mapping[str, Dataset], path: str | Path) -> Path:
    """Write split example IDs to a JSON manifest and return its path."""
    manifest_path = Path(path)
    logger.info("Saving split manifest for %s splits to %s", len(splits), manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    ids_by_split: dict[str, list[str]] = {}
    for name, split in splits.items():
        if "id" not in split.column_names:
            raise ValueError(f"Split {name!r} has no 'id' column")
        ids_by_split[name] = list(split["id"])

    manifest_path.write_text(json.dumps(ids_by_split))
    logger.info("Saved split manifest to %s", manifest_path)
    return manifest_path
