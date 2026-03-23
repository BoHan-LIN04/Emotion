#!/usr/bin/env bash
set -euo pipefail

# 训练博客风格 SAE:
#   MSE(recon, x) + lambda * mean(code_i * ||decoder_i||_2)

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG_PATH="${1:-configs/qwen3_0.6b_small20k.json}"

train_sae --config "${CONFIG_PATH}"

