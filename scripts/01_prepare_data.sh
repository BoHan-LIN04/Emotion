#!/usr/bin/env bash
set -euo pipefail

# 用法:
#   bash scripts/01_prepare_data.sh
#   bash scripts/01_prepare_data.sh configs/smoke_tiny256.json

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG_PATH="${1:-configs/qwen3_0.6b_small20k.json}"

prepare_data --config "${CONFIG_PATH}"

