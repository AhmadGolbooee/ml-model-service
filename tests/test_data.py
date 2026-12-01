from mlservice.data import load_dataset, split


def test_load_dataset_shapes():
    ds = load_dataset("breast_cancer")
    assert ds.X.shape == (569, 30)
    assert ds.y.shape == (569,)
    assert len(ds.feature_names) == 30
    assert set(ds.target_names) == {"malignant", "benign"}


def test_unknown_dataset_raises():
    import pytest
    with pytest.raises(ValueError):
        load_dataset("nope")


def test_split_is_stratified_and_sized():
    ds = load_dataset("breast_cancer")
    X_train, X_test, y_train, y_test = split(ds, test_size=0.25, random_state=1)
    assert abs(len(X_test) - 569 * 0.25) <= 1
    assert len(X_train) + len(X_test) == 569
    # class ratio preserved within ~2 points
    r_all = ds.y.mean()
    assert abs(y_train.mean() - r_all) < 0.02
    assert abs(y_test.mean() - r_all) < 0.02
