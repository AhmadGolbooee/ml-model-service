#!/usr/bin/env bash
# Retrain the model and report the run. Usage: scripts/train.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
python -m mlservice.train
