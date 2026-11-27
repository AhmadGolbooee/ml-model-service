"""Serving logic: wrap a loaded model with validation and prediction helpers."""
from __future__ import annotations

import numpy as np

from .registry import load_latest, LoadedModel


class ModelService:
    def __init__(self, loaded: LoadedModel):
        self.loaded = loaded
        self.n_features = len(loaded.feature_names) or None

    @classmethod
    def from_disk(cls, models_dir=None) -> "ModelService":
        return cls(load_latest(models_dir) if models_dir else load_latest())

    @property
    def version(self) -> str:
        return self.loaded.version

    def _check(self, vector: list[float]) -> np.ndarray:
        arr = np.asarray(vector, dtype=float)
        if self.n_features is not None and arr.shape[0] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, received {arr.shape[0]}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature vector contains non-finite values.")
        return arr.reshape(1, -1)

    def predict(self, vector: list[float]) -> dict:
        arr = self._check(vector)
        proba = float(self.loaded.model.predict_proba(arr)[0, 1])
        label = int(proba >= 0.5)
        names = self.loaded.metadata.get("target_names", ["class_0", "class_1"])
        return {
            "label": label,
            "label_name": names[label] if label < len(names) else str(label),
            "probability": proba,
            "version": self.version,
        }

    def predict_batch(self, instances: list[list[float]]) -> list[dict]:
        return [self.predict(v) for v in instances]
