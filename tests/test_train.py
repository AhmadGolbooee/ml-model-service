import json

from mlservice.config import TrainConfig
from mlservice.train import train


def test_train_writes_versioned_artifact_and_metadata(tmp_path, monkeypatch):
    import mlservice.train as train_mod

    monkeypatch.setattr(train_mod, "MODELS_DIR", tmp_path)
    report = train(TrainConfig(dataset="breast_cancer", test_size=0.3, random_state=0))

    assert set(report["metrics"]) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    # sanity: a real model on this dataset should clear 0.9 accuracy
    assert report["metrics"]["accuracy"] > 0.9
    assert report["n_features"] == 30

    files = list(tmp_path.glob("*.joblib"))
    assert len(files) == 1
    meta = json.loads((tmp_path / "latest.json").read_text())
    assert meta["version"] == report["version"]
    assert (tmp_path / meta["model"]).exists()
