#!/usr/bin/env bash
set -euo pipefail

# 做 feature 富集、top examples 和自动解释。

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG_PATH="${1:-configs/qwen3_0.6b_small20k.json}"

analyze_features --config "${CONFIG_PATH}"

