"""Dataset preparation for SQuAD reward-model experiments."""

import json
import random
from collections.abc import Mapping
from pathlib import Path

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset


def return_dataset(name: str) -> DatasetDict:
    """Load a dataset by name."""
    return load_dataset(name)


def prepare_dataset_split(
    dataset: DatasetDict,
    dev_fraction: float,
    seed: int,
) -> tuple[Dataset, Dataset, Dataset]:
    """Split training data by title and use validation as test data."""
    test_source = dataset["validation"]
    test_titles = set(test_source.unique("title"))
    titles = sorted(set(dataset["train"].unique("title")) - test_titles)
    dev_titles = set(random.Random(seed).sample(titles, int(dev_fraction * len(titles))))
    train_titles = set(titles) - dev_titles
    train_source = dataset["train"].filter(lambda row: row["title"] in train_titles)
    dev_source = dataset["train"].filter(lambda row: row["title"] in dev_titles)
    return train_source, dev_source, test_source


def balanced_subset(data: Dataset, size: int, seed: int) -> Dataset:
    """Sample equal numbers of answerable and unanswerable examples."""
    answerable = data.filter(lambda row: bool(row["answers"]["text"]))
    unanswerable = data.filter(lambda row: not row["answers"]["text"])
    half = size // 2
    return concatenate_datasets([
        answerable.shuffle(seed=seed).select(range(half)),
        unanswerable.shuffle(seed=seed).select(range(half)),
    ]).shuffle(seed=seed)


def save_split_manifest(splits: Mapping[str, Dataset], path: str | Path) -> Path:
    """Save example IDs for each split as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({name: list(split["id"]) for name, split in splits.items()}))
    return path
