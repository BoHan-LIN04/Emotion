#!/usr/bin/env bash
set -euo pipefail

# 提取 residual stream 激活并做 E[||x||^2] = D 的标量归一化。

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG_PATH="${1:-configs/qwen3_0.6b_small20k.json}"
SPLIT="${2:-train}"

extract_activations --config "${CONFIG_PATH}" --split "${SPLIT}"

