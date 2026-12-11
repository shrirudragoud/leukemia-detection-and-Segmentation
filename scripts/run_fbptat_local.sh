#!/usr/bin/env bash
# One command, local CPU: download the images (Kaggle secret), preprocess with HDS + BEEMD, train the FBPTAT classifier for 10 epochs.
# Needs KAGGLE_API_TOKEN (new Kaggle token format), or else KAGGLE_USERNAME and KAGGLE_KEY, set as environment secrets; never put them in a file.
# Usage: bash scripts/run_fbptat_local.sh        (about 25 minutes on 4 cores)
set -euo pipefail
if [ -z "${KAGGLE_API_TOKEN:-}" ]; then
  : "${KAGGLE_USERNAME:?set KAGGLE_API_TOKEN (or KAGGLE_USERNAME and KAGGLE_KEY) in the environment settings}"
  : "${KAGGLE_KEY:?set KAGGLE_KEY in the environment settings}"
fi
cd "$(dirname "$0")/.."

python -c "import torch" 2>/dev/null || pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q -e ".[ml]" kaggle

DL=data/dataset_dl
if [ -z "$(find "$DL" -type d -name Original 2>/dev/null | head -1)" ]; then
  mkdir -p "$DL"
  kaggle datasets download -d mehradaria/leukemia -p "$DL" --unzip
fi
ORIG="$(find "$DL" -type d -name Original | head -1)"
test -d "$ORIG/Benign" || { echo "images not found under $DL"; exit 2; }
echo "images: $ORIG ($(find "$ORIG" -type f | wc -l) files)"

leukemia-pp run --input "$ORIG" --output data/full_run_all --config configs/full_all_representations.json --workers "$(nproc)"
python -c "import json; s=json.load(open('data/full_run_all/run_summary.json')); print(s); assert s['n_ok']==3256 and s['n_failed']==0"
leukemia-ml fbptat --run-dir data/full_run_all --out results_for_paper/fbptat --epochs 10 --patience 10
echo "results in results_for_paper/fbptat (cv_summary.json, cv_summary.md, fold*_predictions.csv, fold*_train_log_*.jsonl)"
