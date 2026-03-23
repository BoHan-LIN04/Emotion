#!/usr/bin/env bash
set -euo pipefail

# 创建独立环境，避免当前系统里的 transformers / wandb 冲突。
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip wheel setuptools
python -m pip install -r requirements.txt
python -m pip install -e .

echo
echo "Environment ready."
echo "Next steps:"
echo "  source .venv/bin/activate"
echo "  wandb login   # or export WANDB_API_KEY=..."

