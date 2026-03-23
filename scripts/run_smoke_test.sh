#!/usr/bin/env bash
set -euo pipefail

# 最小链路 smoke test，默认使用 tiny_256 和 offline W&B。

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG_PATH="${1:-configs/smoke_tiny256.json}"

bash scripts/01_prepare_data.sh "${CONFIG_PATH}"
bash scripts/02_extract_activations.sh "${CONFIG_PATH}" train
bash scripts/03_train_sae.sh "${CONFIG_PATH}"
bash scripts/04_analyze_features.sh "${CONFIG_PATH}"
bash scripts/05_compute_attributions.sh "${CONFIG_PATH}"

