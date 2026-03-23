#!/usr/bin/env bash
set -euo pipefail

# 对分析阶段选出的主特征执行 clamp / ablate。

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG_PATH="${1:-configs/qwen3_0.6b_small20k.json}"

run_interventions --config "${CONFIG_PATH}"

