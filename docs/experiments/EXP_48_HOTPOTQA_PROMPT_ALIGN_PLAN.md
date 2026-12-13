# EXP-48 实验方案：`HotpotQA` 提示词对齐工作一最新口径（0 训练 API 复测）

## 1. 实验背景与动机

通过排查工作一（`GDesigner`）的提交记录（`c9a825b`，2026-12-13 10:57），我们确认工作一已对 `HotpotQAPromptSet` 的工作节点与 `FinalRefer` 决策节点统一增加了 3 条防格式误伤约束：
1. **禁止拒答**：每题必有原文依据，绝不输出 `not mentioned` / `cannot be determined` / `None`；
2. **是非题格式锁定**：Yes/No 问题仅输出 `Yes` 或 `No`，不写整句；
3. **最简原文实体截取**：事实题直接抄录原文最短实体/短语，不添加多余修饰词（消除 `from 1986 to 2013` vs `1986 to 2013` 类格式丢分）。

此前工作二（`arg-designer-agent`）的 `EXP-28`（2 节点，EM `58.75%` / F1 `76.87%`）仍使用未加上述 3 条约束的旧版提示词。本实验（`EXP-48`）将工作二 `HotpotQAPromptSet` **100% 逐字对齐**至工作一 `c9a825b` 相同提示词，在**不重训任何模型（0 训练 API）**的前提下，复测工作二 2 节点模型（`EXP-28`）与官方原生 `ARG-Designer` 在 `HotpotQA` 160 题 Held-Out 上的真实 EM 与 F1。

---

## 2. 实验配置（严格控制唯一变量：提示词对齐工作一）

| 配置项 | 参数设置 |
| :--- | :--- |
| **测试集** | `GDesigner/datasets/new_benchmarks/hotpotqa_200.jsonl[40:]`（严格隔离 160 题 Held-Out） |
| **底座与推理参数** | `qwen-flash`、`T = 1.0`、`ENABLE_THINKING = false`、`max_tokens = 1000`、`num_rounds = 2`、`seed = 42` |
| **模型权重（0 训练 API）** | 复用 `EXP-28` 已训练的 `HotpotQA` 偏好池（`results/exp28_from_scratch/hotpotqa/enriched_pool.pt`）本地 CPU 复原 `EXP-28` 模型（`2.00` 节点，`no_repeat_roles=True`） |
| **提示词改动范围** | 仅同步 `experiment/run_unified_5benchmarks.py` 中 `HotpotQAPromptSet.get_analyze_constraint()` 与 `get_decision_constraint()`，与 `GDesigner/experiments/run_transfer_benchmarks.py`（`c9a825b`）**100% 逐字一致** |
| **评测指标** | 官方 `HotpotQA` **EM** 与 **Token F1**（同时记录整组精确 `PromptTokens` / `CompletionTokens` / `APICalls`） |

---

## 3. 费用、耗时与工程隔离保障

- **待测组别**：仅测工作二 `EXP-28`（160 题 × 2 节点 × 2 轮 + 1 决策 = **800 次** `qwen-flash` 调用）
  - *(注：如需同步复测官方原生 `ARG-Designer` 同提示词对照，额外增加约 1,500 次调用 ≈ +¥1.2 元，可在批准时指定跑 1 组还是 2 组。)*
- **预计 Token**：约 `1.54M` tokens（大部分为输入原文 Prompt）
- **预计费用**：约 **¥0.7–0.9 元人民币**（单测本文组）；若含官方原生对照共约 **¥2.0 元**
- **预计耗时**：约 **2–3 分钟**（单测本文组）
- **零覆盖与断点续跑**：
  - 独立脚本：`experiment/run_exp48_hotpotqa_prompt_align.py`
  - 独立结果目录：`results/exp48_hotpotqa_prompt_align/`（绝不覆盖 `EXP-28` 任何已有结果）
  - 每完成 20 题自动保存 `per_task.json` 并实时打印 `EM`、`F1`、累计 Token 与耗时。

---

## 4. 审批状态

- **当前状态**：**等待用户审阅与批准（尚未修改任何执行代码，尚未启动任何 API 调用）**。
- **批准后操作**：同步提示词 → 跑 `EXP-48` → 输出报告 `docs/experiments/EXP_48_HOTPOTQA_PROMPT_ALIGN_REPORT.md`。
