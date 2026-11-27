"""A tiny model registry: locate the newest artifact and load it with its metadata.

A registry (rather than a hard-coded path) is what lets training and serving be
decoupled: retrain, drop a new artifact in `models/`, and the service picks it up
on the next start without code changes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from .config import MODELS_DIR


@dataclass
class LoadedModel:
    model: Any
    metadata: dict
    version: str
    feature_names: list[str]
    classes: list[int]


def _latest_pair(models_dir: Path) -> tuple[Path, Path]:
    pointer = models_dir / "latest.json"
    if pointer.exists():
        info = json.loads(pointer.read_text())
        model_path = models_dir / info["model"]
        meta_path = model_path.with_suffix(".json")
        if model_path.exists():
            return model_path, meta_path
    models = sorted(models_dir.glob("*.joblib"))
    if not models:
        raise FileNotFoundError(
            f"No model artifacts in {models_dir}. Train one with: python -m mlservice.train"
        )
    latest = models[-1]
    return latest, latest.with_suffix(".json")


def load_latest(models_dir: Path = MODELS_DIR) -> LoadedModel:
    model_path, meta_path = _latest_pair(models_dir)
    model = joblib.load(model_path)
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return LoadedModel(
        model=model,
        metadata=metadata,
        version=metadata.get("version", model_path.stem),
        feature_names=list(metadata.get("feature_names", [])),
        classes=[int(c) for c in getattr(model, "classes_", [0, 1])],
    )
