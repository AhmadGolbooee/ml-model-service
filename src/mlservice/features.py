"""Feature pipeline construction.

Keeping preprocessing inside a scikit-learn `Pipeline` is what makes the saved
artifact self-contained: the exact scaling learned on the training set travels
with the model, eliminating train/serve skew.
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(*, C: float = 1.0, max_iter: int = 1000) -> Pipeline:
    """Standardise features, then fit a logistic-regression classifier."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=max_iter)),
        ]
    )
