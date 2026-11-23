"""Central configuration: paths, model name and split/training parameters."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "models"))


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters and split settings for a training run."""

    dataset: str = "breast_cancer"      # sklearn built-in loader name
    test_size: float = 0.2
    random_state: int = 42
    C: float = 1.0                       # inverse regularisation strength
    max_iter: int = 1000
    model_name: str = "logreg-baseline"
    tags: dict = field(default_factory=dict)


DEFAULT_CONFIG = TrainConfig()
