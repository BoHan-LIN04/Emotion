# Qwen3 × LLM-Emotion SAE

这个仓库在 `/opt/data/private/lbh/nips/code` 中实现了一个可独立运行、可 Git 管理、可 W&B 在线记录的完整项目，用来把《[Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/)》里的核心流程迁移到 `Qwen3` 与 `LLM-Emotion` 上。

项目目标不是一比一复刻 Anthropic 私有基础设施，而是保留它的主干方法：

1. 用 `Qwen3` 中层 `residual stream` 做激活缓存
2. 训练博客式 `SAE`
3. 对特征做富集、top examples 与自动解释
4. 做 prompt-level attribution
5. 做 feature clamp / ablation intervention

## 当前默认设定

- 默认模型：`Qwen/Qwen3-0.6B`
- 备选模型：`Qwen/Qwen3-1.7B`
- 默认数据：`jzhang92/LLM-Emotion`
- 默认数据预设：`small_20k`
- 默认 SAE：dense ReLU SAE，损失为
  `MSE(recon, x) + lambda * mean(code_i * ||decoder_i||_2)`

说明：

- 你原计划里写到 `LLM-Emotion` 是 433k，但公开页面当前显示约 `43.34k` 条样本，所以代码里按真实规模做了 `tiny_256 / small_20k / medium_40k / full_all` 四种预设。
- 自动解释部分提供的是**开源近似版**：
  - 默认启发式关键词总结
  - 可选本地 `Qwen3` judge
  - 不是 Anthropic 内部的 Claude/Opus 自动解释链路

## 目录结构

- `src/llm_emotion_sae/`
  - `data/` 数据准备与激活缓存
  - `model/` Qwen3 hook 和 chat template 封装
  - `sae/` SAE 结构与训练目标
  - `analysis/` 特征分析与自动解释
  - `causal/` attribution 与 intervention
  - `cli/` 6 个可执行入口
- `configs/` 预设实验配置
- `prompts/` attribution / intervention prompt bank
- `scripts/` 环境安装、逐步执行、一键全流程
- `tests/` 基础单元测试

## 环境配置

当前系统 Python 里已经观察到：

- `transformers` 依赖损坏
- `wandb` 未安装

所以请优先使用本仓库的独立虚拟环境：

```bash
cd /opt/data/private/lbh/nips/code
bash scripts/setup_env.sh
source .venv/bin/activate
```

W&B 在线记录需要登录：

```bash
wandb login
```

或者：

```bash
export WANDB_API_KEY=your_key_here
```

如果你暂时不想联网记录，可以把配置里的 `wandb_mode` 改成 `offline` 或 `disabled`。

可选的 Hugging Face 缓存目录：

```bash
export HF_HOME=/opt/data/private/.cache/huggingface
```

## Git 管理

仓库已按本地 Git 工作流组织。常用命令：

```bash
cd /opt/data/private/lbh/nips/code
git status
git log --oneline --decorate -n 10
```

如果你后续要接远程仓库：

```bash
git remote add origin <YOUR_REMOTE_URL>
git branch -M main
git push -u origin main
```

## 逐步执行

默认配置：

```bash
source .venv/bin/activate
bash scripts/01_prepare_data.sh
bash scripts/02_extract_activations.sh
bash scripts/03_train_sae.sh
bash scripts/04_analyze_features.sh
bash scripts/05_compute_attributions.sh
bash scripts/06_run_interventions.sh
```

一键全流程：

```bash
source .venv/bin/activate
bash scripts/run_full_pipeline.sh
```

最小 smoke test：

```bash
source .venv/bin/activate
bash scripts/run_smoke_test.sh
```

## 常用配置

- `configs/qwen3_0.6b_small20k.json`
- `configs/qwen3_1.7b_small20k.json`
- `configs/smoke_tiny256.json`

每个 CLI 都支持：

```bash
<command> --config configs/qwen3_0.6b_small20k.json
```

并且配置里可以统一控制：

- `experiment_name`
- `model_name`
- `layer_idx`
- `dataset_preset`
- `max_length`
- `expansion_factor`
- `num_steps`
- `l1_coef`
- `wandb_project`

## 输出目录规划

所有运行结果都会自动落在：

```text
outputs/<experiment_slug>/
  data/
  cache/
  sae/
  analysis/
  causal/
  reports/
```

其中 `<experiment_slug>` 会由：

```text
experiment_name + model_name + layer_idx + dataset_preset
```

稳定拼出来，避免不同实验互相覆盖。

## 6 个 CLI

### 1. 数据准备

```bash
prepare_data --config configs/qwen3_0.6b_small20k.json
```

输出：

- `train.jsonl`
- `validation.jsonl`
- `test.jsonl`
- `split_manifest.json`
- `labels.json`

### 2. 激活提取

```bash
extract_activations --config configs/qwen3_0.6b_small20k.json --split train
```

输出：

- `activations.f16.mmap`
- `sample_ids.i32.mmap`
- `token_ids.i32.mmap`
- `token_positions.i32.mmap`
- `labels.u8.mmap`
- `metadata.json`

### 3. SAE 训练

```bash
train_sae --config configs/qwen3_0.6b_small20k.json
```

输出：

- `sae_final.pt`
- `feature_max_activation.npy`
- `train_summary.json`

### 4. 特征分析

```bash
analyze_features --config configs/qwen3_0.6b_small20k.json
```

输出：

- `feature_statistics.json/csv`
- `selected_features.json`
- `top_examples.json`
- `auto_interpretation.json`
- `analysis_report.md`

### 5. Attribution

```bash
compute_attributions --config configs/qwen3_0.6b_small20k.json
```

输出：

- `attributions.json`
- `attributions.csv`
- `attribution_report.md`

### 6. Intervention

```bash
run_interventions --config configs/qwen3_0.6b_small20k.json
```

输出：

- `interventions.json`
- `intervention_report.md`

## 进度条与在线记录

项目里所有长步骤都加入了 `tqdm`：

- 数据加载
- 长度估计
- 激活提取
- SAE 训练
- 特征统计
- top examples 收集
- prompt-level attribution
- interventions

同时每个 CLI 都会：

- `wandb.init(...)`
- 记录 config
- 记录关键标量
- 上传该阶段目录为 artifact

## 参数说明

训练和执行里几个最重要的参数都已经在代码里加了简短注释，尤其包括：

- `layer_idx`
- `token_mode`
- `expansion_factor`
- `l1_coef`
- `l1_warmup_steps`
- `clamp_factor`

## 测试

先做静态编译：

```bash
python -m compileall src tests
```

再跑基础单测：

```bash
PYTHONPATH=src python -m pytest tests -q
```

## 注意事项

- `run_interventions` 默认只对 `emotion` 类 prompt 使用分析阶段挑出的 feature。
- `compute_attributions` 目前采用 next-token logit difference 的简化实现，保留了博客的核心思路，但不是 Anthropic 内部完整评估栈。
- 如果 `target_token` / `baseline_token` 被 tokenizer 切成多个 token，当前实现会取第一个 token，并在输出里保留该事实。
