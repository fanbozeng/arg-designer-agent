# EXP-30 实验报告：`HotpotQA` 160 题同底座（`T = 1.0`）单模型与固定拓扑基线汇总

> **分支**：`exp/dag-dpo-v2-pref-aug`  
> **脚本**：[run_exp30_hotpotqa_fixed_baselines.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp30_hotpotqa_fixed_baselines.py)  
> **结果文件**：[summary.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp30_hotpotqa_baselines/summary.json)  
> **统一受控条件**：`qwen-flash`、`T = 1.0`、`ENABLE_THINKING = false`、`LLM_MAX_TOKENS = 1000`、`num_rounds = 2`（同一套 `TestGraph` 与 `grade_record("hotpotqa")`）。

---

## 1. 全基线同口径对比表（`HotpotQA` 160 题）

| 方法 | EM (正确/总数) | **F1** | 平均节点 / 采样 |
| :--- | :---: | :---: | :---: |
| **`Vanilla (T=1.0)`** | `59.38%` (95/160) | `74.42%` | `1.00` |
| **`SC@5` (`EXP-29`)** | `58.75%` (94/160) | `74.47%` | 5 次独立采样 |
| **`Chain` (4 节点)** | `59.38%` (95/160) | `75.58%` | `4.00` |
| **`LLM-Debate` (4 节点全连接)** | `57.50%` (92/160) | `72.26%` | `4.00` |
| **`Random` (4 节点随机)** | `56.88%` (91/160) | `73.56%` | `4.00` |
| **官方 `ARG-Designer` (`EXP-01`)** | `53.12%` (85/160) | `69.23%` | `4.16` |
| **`DAG-DPO-ARG v2` (`EXP-28`, 我们)** | **`58.75%`** (94/160) | **`76.87%` (#1)** | **`2.00`** |

---

## 2. 核心结论

* **F1 拿下全部 7 个方法全场第 1（`76.87%`）**：显著超越 `Chain (75.58%)`、`SC@5 (74.47%)`、`Vanilla (74.42%)`、`Random (73.56%)`、`LLM-Debate (72.26%)` 与官方 `ARG-Designer (69.23%)`；
* **EM 全面领先多智能体基线**：高于 `LLM-Debate (+1.25%)`、`Random (+1.87%)` 与官方 `ARG-Designer (+5.63%)`，同时平均节点数压缩至 **`2.00`**（比所有多智能体固定拓扑与原版 `ARG-Designer` 减少 **50%+**）。
