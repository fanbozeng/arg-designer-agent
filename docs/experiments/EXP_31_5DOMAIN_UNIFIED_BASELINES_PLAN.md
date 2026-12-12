# EXP-31 实验方案：补齐其余 4 域（`HumanEval+ / MBPP+ / AQuA / MMLU-Pro`）同仓库统一基线（`T = 1.0`）

> **适用分支**：`exp/dag-dpo-v2-pref-aug`  
> **目标**：将刚刚在 `HotpotQA` 上验证通过的 5 组同仓库受控基线（`Vanilla (T=1.0)`、`SC@5`、`Chain`、`LLM-Debate`、`Random`），完整补齐到其余 4 个域（836 题），从而在**同一仓库、同一底座（`qwen-flash`, `T=1.0`, `max_tokens=1000`）、同一评测代码**下凑齐完整的 **5 域 996 题 × 7 方法主表**。

---

## 1. 哪些需要补跑？哪些无需重跑？

| 基线类别 | 方法 | 当前状态 | 本次安排 |
| :--- | :--- | :--- | :---: |
| **单模型 (`T=1.0`)** | `Vanilla (T=1.0)` | `HotpotQA` 已有（`EXP-30`） | **补跑其余 4 域**（836 题） |
| **单模型采样 (`T=1.0`)** | `SC@5 (CoT×5)` | `HotpotQA` 已有（`EXP-29`） | **补跑其余 4 域**（836 题） |
| **固定拓扑 (`T=1.0`)** | `Chain` / `LLM-Debate` / `Random` | `HotpotQA` 已有（`EXP-30`） | **补跑其余 4 域**（836 题） |
| **原生主基线** | 官方 `ARG-Designer` | **5 域全齐**（`EXP-01` / `EXP-23B`） | 无需重跑 |
| **本文方法** | `DAG-DPO-ARG v2 (EXP-18/28)` | **5 域全齐**（宏平均 `83.40%`） | 无需重跑 |
| **外部可学习 SOTA** | `GPTSwarm` / `AgentPrune` / `AgentDropout` / `G-Designer` / `工作一` | 隔壁 `GDesigner` 仓库 **5 域全齐** | **无需重复造轮子**（直接引用工作一已有实测表；仅需 0 API 读取 `HotpotQA` F1 对齐） |

---

## 2. 预计 API 调用与费用预算（需用户确认后开跑）

| 执行方案 | 覆盖范围 | 预计 API 调用（`qwen-flash`） | 预计费用 | 预计耗时 |
| :--- | :--- | :---: | :---: | :---: |
| **方案 A（推荐：先补单模型 2 组）** | 4 域（836 题）× `Vanilla (T=1.0)` + `SC@5` | ~5,016 次 | **约 ¥1.60 元** | ~15 分钟 |
| **方案 B（全补齐 5 组）** | 4 域（836 题）× `Vanilla` + `SC@5` + `Chain` + `LLM-Debate` + `Random` | ~27,500 次 | **约 ¥8.80 元** | ~90–120 分钟 |

---

## 3. 工程与落盘规范

* **脚本路径**：`experiment/run_exp31_4domain_baselines.py`（支持 `--benchmarks` 与 `--methods` 自由组合，每 20 题实时打印进度，支持按 `(域, 方法)` 强断点续跑）；
* **独立隔离目录**：全部结果落盘于 `results/exp31_4domain_baselines/`，**绝对不覆盖任何历史数据**；
* **最终报告**：`docs/experiments/EXP_31_5DOMAIN_MASTER_BASELINES_REPORT.md`（自动汇总 `HotpotQA` + 其余 4 域，输出可直接粘贴进大论文的完整 5 域 996 题主实验大表）。
