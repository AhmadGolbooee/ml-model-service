"""FastAPI application. The model is loaded lazily and cached on first use.

`create_app` takes an optional `models_dir` so tests can point it at a temporary
artifact directory without touching global state.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException

from . import __version__
from .config import MODELS_DIR
from .schemas import (
    BatchPrediction,
    BatchPredictRequest,
    HealthResponse,
    PredictRequest,
    Prediction,
)
from .model_service import ModelService


def create_app(models_dir: Path | str | None = None) -> FastAPI:
    directory = Path(models_dir) if models_dir is not None else MODELS_DIR

    app = FastAPI(
        title="ML Model Service",
        version=__version__,
        description="Serve a versioned scikit-learn classifier over HTTP.",
    )

    @lru_cache(maxsize=1)
    def get_service() -> ModelService:
        return ModelService.from_disk(directory)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        try:
            svc = get_service()
            return HealthResponse(status="ok", model_loaded=True, version=svc.version)
        except FileNotFoundError:
            return HealthResponse(status="ok", model_loaded=False, version=None)

    @app.get("/model")
    def model_info():
        try:
            return get_service().loaded.metadata
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))

    @app.post("/predict", response_model=Prediction)
    def predict(req: PredictRequest) -> Prediction:
        try:
            svc = get_service()
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
        try:
            return Prediction(**svc.predict(req.features))
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    @app.post("/predict/batch", response_model=BatchPrediction)
    def predict_batch(req: BatchPredictRequest) -> BatchPrediction:
        try:
            svc = get_service()
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
        try:
            preds = svc.predict_batch(req.instances)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        return BatchPrediction(predictions=[Prediction(**p) for p in preds])

    return app


app = create_app()
