# EXP-51 实验方案：代码双域 `num_rounds = 3` 严格口径对齐评测

## 1. 实验动机
- 非代码 3 域（`MMLU-Pro`、`AQuA-RAT`、`HotpotQA`）中，全部多智能体基线与本文 `DAG-DPO-ARG v2` 均已 100% 统一为 `num_rounds = 2`。
- 代码双域（`HumanEval+` 124 题、`MBPP+` 338 题）中，工作一基线群（`G-Designer / GPTSwarm / AgentPrune / AgentDropout / Chain / LLM-Debate` 等）采用 `num_rounds = 3`，而本文此前沿用 `ARG-Designer` 默认的 `num_rounds = 2`。
- 为彻底堵死审稿人对“少跑 1 轮导致 Token 更低”的潜在质疑，本实验在**0 训练 API**的前提下，直接加载已训好的 `EXP-36` 冻结权重，在 `HumanEval+` 与 `MBPP+` 上以 **`num_rounds = 3`** 执行严格同口径评测，并记录精确 Token、API 次数与官方 Strict `EvalPlus Plus` 准确率。

## 2. 受控实验配置
- **底座与采样**：`qwen-flash`、`ENABLE_THINKING=false`、`T=1.0`、`max_tokens=1000`、`seed=42`、**`num_rounds=3`**。
- **模型权重**：直接加载 `results/exp36_code_plus_aligned/{humaneval_plus,mbpp_plus}/exp36_model.pth`（`no_repeat_roles=True`，0 训练 API）。
- **评测尺子**：官方 `evalplus.evaluate`（`Base Pass@1` 与 `Strict Plus Pass@1`）。
- **输出目录**：`results/exp51_code_rounds3_align/`（零覆盖历史结果）。

## 3. 成本与耗时预估
- **`HumanEval+`（124 题，`rounds=3`）**：约 `850 ~ 1,100` 次 API（约 `0.75M` Token，耗时 ~3 分钟）。
- **`MBPP+`（338 题，`rounds=3`）**：约 `1,350 ~ 1,650` 次 API（约 `0.85M` Token，耗时 ~6 分钟）。
- **合计**：约 **`2,200 ~ 2,750` 次 API**，约 `1.6M` Token，预计费用 **¥1.3 ~ ¥2.0**，总耗时约 **9 分钟**。
