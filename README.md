# ML Model Service

An end-to-end machine-learning deployment: train a classifier, version the
artifact, serve it over a typed HTTP API, and ship it in a container — with the
preprocessing and the model bundled together so training and serving cannot
drift apart.

## What "end-to-end" means here

```
data → pipeline → train → versioned artifact → registry → FastAPI → Docker → CI
```

Every arrow is implemented and testable:

- **Data** (`data.py`): loads a dataset and does a stratified train/test split.
- **Pipeline** (`features.py`): `StandardScaler` + `LogisticRegression` in one
  scikit-learn `Pipeline`, so preprocessing travels with the model.
- **Train** (`train.py`): fits, evaluates, and writes
  `models/<name>-<timestamp>.joblib` plus a `.json` metadata sidecar.
- **Registry** (`registry.py`): locates the latest artifact via `latest.json`.
- **Serve** (`app.py`): FastAPI endpoints with Pydantic validation.
- **Ship** (`Dockerfile`): multi-stage build that trains in the builder and
  ships a slim, non-root runtime image with a healthcheck.
- **CI** (`.github/workflows/ci.yml`): installs, trains, tests, and smoke-tests
  the live API.

## Quick start

```bash
pip install -r requirements-dev.txt
make train            # writes a versioned artifact into models/
make serve            # http://localhost:8000  (docs at /docs)
make test             # 16 tests
```

```bash
# predict
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d "{\"features\": $(python -c 'from sklearn.datasets import load_breast_cancer; import json; print(json.dumps(load_breast_cancer().data[0].tolist()))')}"
```

## API

| Method | Path | Purpose |
|--------|------|---------|
| GET  | `/health` | Liveness + whether a model is loaded |
| GET  | `/model` | Metadata of the loaded model (version, metrics, features) |
| POST | `/predict` | Single prediction → label, label_name, probability, version |
| POST | `/predict/batch` | Many predictions in one call |

Invalid input is rejected with `422` before reaching the model; a missing
artifact yields `503`. Interactive OpenAPI docs are served at `/docs`.

## Docker

```bash
make docker-build
make docker-run       # http://localhost:8000
```

## Layout

```
src/mlservice/
  config.py         paths + TrainConfig
  data.py           dataset loading + stratified split
  features.py       the scikit-learn pipeline
  train.py          fit / evaluate / persist
  registry.py       latest-artifact lookup
  model_service.py  thin serving wrapper (validation + predict)
  schemas.py        Pydantic request/response models
  app.py            FastAPI app (create_app is test-injectable)
tests/              pytest: data, training, registry, service, and API
docs/model-card.md  model card
```

## Design notes

- **One artifact, no skew.** Because scaling lives inside the serialized
  `Pipeline`, the served model applies exactly the preprocessing it was trained
  with.
- **Testable app.** `create_app(models_dir=...)` lets the API tests run against a
  tiny synthetic model in a temp directory — fast, and decoupled from the real
  (slower) training run.
- **Swappable data.** All dataset knowledge is behind `load_dataset`, so moving
  to a CSV or warehouse source touches one function.

## License

MIT © Seyed Ahmad Golbooee
