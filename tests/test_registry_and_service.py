import pytest

from mlservice.registry import load_latest
from mlservice.model_service import ModelService


def test_load_latest_reads_pointer(trained_dir):
    loaded = load_latest(trained_dir)
    assert loaded.version == "test-20260101-000000"
    assert len(loaded.feature_names) == 4
    assert loaded.classes == [0, 1]


def test_load_latest_raises_when_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_latest(tmp_path)


def test_predict_shape_and_range(trained_dir, sample_vector):
    svc = ModelService.from_disk(trained_dir)
    out = svc.predict(sample_vector)
    assert set(out) == {"label", "label_name", "probability", "version"}
    assert out["label"] in (0, 1)
    assert 0.0 <= out["probability"] <= 1.0


def test_wrong_feature_count_raises(trained_dir):
    svc = ModelService.from_disk(trained_dir)
    with pytest.raises(ValueError, match="Expected 4 features"):
        svc.predict([0.1, 0.2])


def test_non_finite_feature_raises(trained_dir):
    svc = ModelService.from_disk(trained_dir)
    with pytest.raises(ValueError, match="non-finite"):
        svc.predict([0.1, float("nan"), 0.3, 0.4])


def test_batch_predicts_every_instance(trained_dir):
    svc = ModelService.from_disk(trained_dir)
    out = svc.predict_batch([[0.1] * 4, [0.9] * 4, [0.5] * 4])
    assert len(out) == 3
