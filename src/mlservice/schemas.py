"""Pydantic request/response models — the API contract, validated automatically."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, conlist


class PredictRequest(BaseModel):
    # Exactly 30 features for the breast-cancer model. Named for clarity in docs;
    # validation of the *count* happens here, semantic checks in the service.
    features: conlist(float, min_length=1) = Field(
        ..., description="Feature vector, length must match the trained model."
    )


class Prediction(BaseModel):
    label: int = Field(..., description="Predicted class index")
    label_name: str
    probability: float = Field(..., ge=0, le=1)
    version: str


class BatchPredictRequest(BaseModel):
    instances: conlist(conlist(float, min_length=1), min_length=1) = Field(
        ..., description="List of feature vectors."
    )


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    version: str | None = None
