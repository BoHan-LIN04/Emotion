#!/usr/bin/env bash
set -euo pipefail

# 一键跑完整流程:
# 1) 准备数据
# 2) 提取激活
# 3) 训练 SAE
# 4) 分析特征
# 5) 计算 attribution
# 6) 跑 intervention

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG_PATH="${1:-configs/qwen3_0.6b_small20k.json}"

bash scripts/01_prepare_data.sh "${CONFIG_PATH}"
bash scripts/02_extract_activations.sh "${CONFIG_PATH}" train
bash scripts/03_train_sae.sh "${CONFIG_PATH}"
bash scripts/04_analyze_features.sh "${CONFIG_PATH}"
bash scripts/05_compute_attributions.sh "${CONFIG_PATH}"
bash scripts/06_run_interventions.sh "${CONFIG_PATH}"

