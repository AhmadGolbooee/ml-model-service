# Model card — Logistic Regression baseline

## Overview
| | |
|---|---|
| Task | Binary classification (malignant vs. benign) |
| Dataset | Wisconsin Diagnostic Breast Cancer (569 samples, 30 numeric features) |
| Algorithm | `StandardScaler` → `LogisticRegression` (scikit-learn `Pipeline`) |
| Versioning | `models/<name>-<UTC timestamp>.joblib` + sidecar `.json` metadata |

## Intended use
A reference baseline and a demonstration of an end-to-end ML pipeline. **Not a
medical device and not for clinical use.**

## Training & evaluation
Stratified 80/20 split (`random_state=42`). Held-out test metrics on a
representative run:

| Metric | Value |
|--------|-------|
| Accuracy | 0.982 |
| Precision | 0.986 |
| Recall | 0.986 |
| F1 | 0.986 |
| ROC-AUC | 0.995 |

## Why a Pipeline in one artifact
Bundling the scaler and classifier into a single `Pipeline` guarantees the exact
preprocessing fitted on the training data is applied at inference time. This
removes *train/serve skew*, the most common silent failure in deployed ML: the
model never sees differently-scaled inputs than it was trained on.

## Limitations
- Small, clean, balanced dataset; real clinical data would need calibration,
  subgroup analysis and drift monitoring.
- No probability calibration step; `predict_proba` is the raw logistic output.
- Threshold fixed at 0.5 for the served label (the probability is returned too,
  so consumers can apply their own threshold).

## Retraining
`make train` (or `scripts/train.sh`) writes a new versioned artifact and updates
`models/latest.json`. The service reads that pointer at startup, so deploying a
new model is "train, drop the file, restart" — no code change.
