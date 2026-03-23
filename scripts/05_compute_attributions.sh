#!/usr/bin/env bash
set -euo pipefail

# 对 prompt bank 计算 feature attribution。

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG_PATH="${1:-configs/qwen3_0.6b_small20k.json}"

compute_attributions --config "${CONFIG_PATH}"

