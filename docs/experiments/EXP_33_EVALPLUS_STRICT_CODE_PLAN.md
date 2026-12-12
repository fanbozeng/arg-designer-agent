# EXP-33 实验方案：`DAG-DPO-ARG v2 (EXP-18)` 官方严格 `EvalPlus`（Base & Plus 80x 测例）代码域对齐评测

> **适用分支**：`exp/dag-dpo-v2-pref-aug`  
> **核心目的**：此前 `EXP-18` 的代码结果仅保存了基础 `assert`（Base 口径）的 `acc`，未保存原始生成代码。本实验复用已缓存的 `enriched_pool.pt`（**0 次补采 API**），用 `EXP-18` 模型重新生成代码并保存为标准 `EvalPlus` 格式的 `samples.jsonl`，随后调用与工作一完全一致的官方 **`evalplus.evaluate` 评测器**，产出 100% 同口径的 **`Base Pass@1` 与 `Plus Pass@1`**，实现工作一与工作二在 13 方法大表中的绝对公平对齐！

---

## 1. 评测范围与严格对齐条件

| 数据集 | 评测题数 | 模型与训练池（0 补采 API） | 评测器（与工作一 100% 一致） |
| :--- | :---: | :--- | :--- |
| **`MBPP+`** | 338 题 Held-Out | `EXP-18`（复用 `results/exp18_mbpp_plus/enriched_pool.pt`） | 官方 `evalplus.evaluate --dataset mbpp`（同时报 Base & Plus） |
| **`HumanEval+`** | 124 题 Held-Out | `EXP-18`（复用 `results/exp18_humaneval_plus/enriched_pool.pt`） | 官方 `evalplus.evaluate --dataset humaneval`（同时报 Base & Plus） |

* **底座与采样参数**：`qwen-flash`、`T = 1.0`、`ENABLE_THINKING = false`、`LLM_MAX_TOKENS = 1000`、`num_rounds = 2`、`no_repeat_roles = True`、`seed = 42`。

---

## 2. 预计 API 调用与费用预算（需用户确认后开跑）

| 域 | 题数 | 预计 API 调用（2 节点 × 2 轮） | 预计费用 | 预计耗时 |
| :--- | :---: | :---: | :---: | :---: |
| **`MBPP+`** | 338 题 | ~1,350 次 | 约 ¥0.44 元 | ~9 分钟 |
| **`HumanEval+`** | 124 题 | ~500 次 | 约 ¥0.16 元 | ~4 分钟 |
| **合计（两代码域全对齐）** | **462 题** | **~1,850 次** | **约 ¥0.60 元** | **~13 分钟** |

---

## 3. 工程保障

* **脚本路径**：`experiment/run_exp33_evalplus_strict.py`（每 20 题实时打印进度 + 每 20 题落盘 `samples.jsonl` 支持断点续跑）；
* **独立隔离目录**：全部结果保存在 `results/exp33_evalplus_strict/`，绝不覆盖任何历史数据；
* **最终产出**：`docs/experiments/EXP_33_EVALPLUS_STRICT_REPORT.md`（与工作一 13 方法大表 100% 同尺子对齐）。
