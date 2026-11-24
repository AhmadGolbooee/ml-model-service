"""Dataset loading and splitting.

A single `load_dataset` indirection means the service is not welded to one
dataset: swapping in a CSV loader for a different problem touches only this file.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    target_names: list[str]
    description: str


def load_dataset(name: str = "breast_cancer") -> Dataset:
    if name != "breast_cancer":
        raise ValueError(f"Unknown dataset '{name}'")
    bunch = load_breast_cancer()
    return Dataset(
        X=bunch.data.astype(float),
        y=bunch.target.astype(int),
        feature_names=list(bunch.feature_names),
        target_names=list(bunch.target_names),
        description="Wisconsin Diagnostic Breast Cancer (569 samples, 30 features).",
    )


def split(dataset: Dataset, *, test_size: float = 0.2, random_state: int = 42):
    """Stratified split so class balance is preserved in both partitions."""
    return train_test_split(
        dataset.X,
        dataset.y,
        test_size=test_size,
        random_state=random_state,
        stratify=dataset.y,
    )
