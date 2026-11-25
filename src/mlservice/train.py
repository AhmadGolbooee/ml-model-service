"""Training entry point: fit, evaluate, and persist a versioned artifact."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from .config import MODELS_DIR, TrainConfig, DEFAULT_CONFIG
from .data import load_dataset, split
from .features import build_pipeline


def train(config: TrainConfig = DEFAULT_CONFIG) -> dict:
    """Train and return a run report; also writes model + metadata to disk."""
    dataset = load_dataset(config.dataset)
    X_train, X_test, y_train, y_test = split(
        dataset, test_size=config.test_size, random_state=config.random_state
    )

    pipeline = build_pipeline(C=config.C, max_iter=config.max_iter)
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
    }

    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    metadata = {
        "model_name": config.model_name,
        "version": version,
        "dataset": config.dataset,
        "n_features": dataset.X.shape[1],
        "feature_names": dataset.feature_names,
        "target_names": dataset.target_names,
        "classes": [int(c) for c in pipeline.classes_],
        "metrics": metrics,
        "params": {"C": config.C, "max_iter": config.max_iter, "test_size": config.test_size},
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_pipeline": ["StandardScaler", "LogisticRegression"],
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"{config.model_name}-{version}.joblib"
    meta_path = MODELS_DIR / f"{config.model_name}-{version}.json"
    joblib.dump(pipeline, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2))

    # `latest` symlink-equivalent: a small pointer file the API reads on boot.
    (MODELS_DIR / "latest.json").write_text(json.dumps({"model": model_path.name, "version": version}))

    metadata["model_path"] = str(model_path)
    return metadata


if __name__ == "__main__":
    report = train()
    print(json.dumps(report["metrics"], indent=2))
    print(f"saved -> {report['model_path']}")
