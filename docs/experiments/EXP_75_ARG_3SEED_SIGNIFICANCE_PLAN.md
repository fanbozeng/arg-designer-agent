# EXP-75：工作二 `HumanEval+` 原生 `ARG-Designer` 3-Seed 复现与显著性对照实验对齐文档

## 1. 分支与代码版本
- **当前 Git 分支**：`exp/dag-dpo-v2-pref-aug`
- **基线提交**：`14123b7`
- **执行脚本**：`experiment/run_exp75_arg_3seed.py`

## 2. 数据集与切分口径
- **数据集**：`HumanEval+`（共 164 题；前 40 题 Cold-Start，后 **124 题严格 Held-Out 测试**）。
- **已有数据复用**：
  - `OrthoDAG` 3-Seed（`seed ∈ {42, 43, 44}`）：已完成（`87.10% / 84.68% / 87.90%`，均值 `86.56% ± 1.37%`，Token `0.69M`，`0/372` 重复）；
  - `ARG-Designer`（$K=2$，`seed = 42`）：已完成（`84.68%`）。
- **本次补跑**：原生 `ARG-Designer` 在同一份 `cold_start` 数据（`results/exp01_recheck/humaneval_plus_orig/argdesigner_work_humaneval_plus_seed42/cold_start`）上，分别以 **`seed = 43`** 与 **`seed = 44`** 从头训练生成器（CPU）并在 124 题 Held-Out 上评测。

## 3. 模型与 API 配置
- **LLM 模型**：`qwen-flash`
- **API 入口**：`BASE_URL` / `API_KEY` 读取自本地 `.env`（`https://dashscope.aliyuncs.com/compatible-mode/v1`，严禁入库）
- **推理参数**：`temperature = 1.0`，`max_tokens = 1000`，`ENABLE_THINKING = false`，通信轮数 $K = 2$，`no_repeat_roles = False`

## 4. 训练与评测流程
- **生成器重训超参**（与 `seed=42` `configuration.txt` 严格一致）：`epochs = 40`，`lr = 1e-4`，`batch_size = 8`，`hidden_size = 256`，`max_prev_node = 3`，`is_dag = True`，随机种子 `43` / `44`；
- **判题与统计**：官方 `evalplus.evaluate --dataset humaneval` Strict Plus Pass@1（兼报 Base Pass@1）；随后合并 3-Seed 结果，与 `OrthoDAG` 3-Seed 执行 **10,000 次 Cluster Bootstrap 显著性检验**（与工作一表 5 口径完全一致）。

## 5. 产物保存路径（不入库）
- `results/exp75_arg_3seed/seed43/`、`results/exp75_arg_3seed/seed44/`、`results/exp75_arg_3seed/summary.json`
- 日志：`logs/exp75/exp75_arg_3seed.log`

## 6. 实验目的
补齐工作二表 7 中原生 `ARG-Designer` 的 3-Seed 稳定性与重训显著性对照，使工作二与工作一表 5 在“独立 3-Seed 重训稳定性 + Cluster Bootstrap $p$ 值”维度上完全对称。
