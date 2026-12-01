"""Shared fixtures. A tiny synthetic model is persisted so tests never depend on
the real (and slow) training run or on any artifact committed to the repo."""
import json

import joblib
import numpy as np
import pytest

from mlservice.features import build_pipeline

N_FEATURES = 4
VERSION = "test-20260101-000000"


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    rng = np.random.RandomState(0)
    X = rng.rand(80, N_FEATURES)
    y = (X[:, 0] + X[:, 1] > 1).astype(int)

    pipe = build_pipeline()
    pipe.fit(X, y)

    model_file = d / f"synthetic-{VERSION}.joblib"
    joblib.dump(pipe, model_file)
    meta = {
        "model_name": "synthetic",
        "version": VERSION,
        "feature_names": [f"f{i}" for i in range(N_FEATURES)],
        "target_names": ["neg", "pos"],
        "classes": [0, 1],
        "metrics": {"accuracy": 1.0},
    }
    (d / f"synthetic-{VERSION}.json").write_text(json.dumps(meta))
    (d / "latest.json").write_text(json.dumps({"model": model_file.name, "version": VERSION}))
    return d


@pytest.fixture
def sample_vector():
    return [0.5] * N_FEATURES
