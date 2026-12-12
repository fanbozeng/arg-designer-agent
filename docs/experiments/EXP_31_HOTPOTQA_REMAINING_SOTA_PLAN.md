# EXP-31 实验方案：`HotpotQA`（160 题）5 个可学习 SOTA 基线全量从头重跑（EM + F1 + Token）

> **适用分支**：`exp/dag-dpo-v2-pref-aug`  
> **核心要求**：不复用隔壁仓库任何历史日志，在 **`HotpotQA`（40 题训练 + 160 题 Held-Out 测试）** 上，直接调用隔壁 `GDesigner` 仓库原生脚本 [run_transfer_benchmarks.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/experiments/run_transfer_benchmarks.py)（不修改隔壁仓库代码），将以下 **5 个可学习 SOTA 方法全部从头重新训练并评测**，同时统计 **EM、F1、Eval Tokens**。

---

## 1. 待从头重跑的 5 个可学习 SOTA 方法

| 序号 | 方法 | 运行脚本（原生） | 独立输出目录（0 覆盖旧数据） |
| :---: | :--- | :--- | :--- |
| 1 | **`G-Designer (ICML'25)`** | `GDesigner/experiments/run_transfer_benchmarks.py` | `results/exp31_hotpotqa_sota/gdesigner/` |
| 2 | **`工作一 Ours (DAGMA+Edge-GRPO)`** | `GDesigner/experiments/run_transfer_benchmarks.py` | `results/exp31_hotpotqa_sota/ours_work1/` |
| 3 | **`GPTSwarm (ICML'24)`** | `GPTSwarm/experiments/run_unified_5benchmarks.py` | `results/exp31_hotpotqa_sota/gptswarm/` |
| 4 | **`AgentPrune (ICLR'25)`** | `AgentPrune/experiments/run_unified_eval.py` | `results/exp31_hotpotqa_sota/agentprune/` |
| 5 | **`AgentDropout (ACL'25)`** | `AgentDropout/experiments/run_unified_eval.py` | `results/exp31_hotpotqa_sota/agentdropout/` |

---

## 2. 统一受控条件（与本仓库 `EXP-28 / EXP-29 / EXP-30` 对齐）

* **数据集**：同一份 `datasets/new_benchmarks/hotpotqa_200.jsonl`（前 40 题训练，后 160 题 Held-Out 测试）
* **底座与超参**：`qwen-flash`、`T = 1.0`、`--no-enable-thinking`、`max_tokens = 1000`、`num_rounds = 2`、`seed = 42`
* **评测指标**：同时报告 **EM**、**F1** 与 **Eval Tokens**，与本仓库 `EXP-28`（`EM 58.75% / F1 76.87%`）及 `EXP-29/30` 组成完整的 **12 方法 `HotpotQA` 终极对比表**。

---

## 3. 预计 API 调用与费用预算（需用户确认后开跑）

| 范围 | 预计 API 调用（`qwen-flash`） | 预计费用 | 预计耗时 |
| :--- | :---: | :---: | :---: |
| 单个可学习 SOTA（40 题训 + 160 题测） | ~2,000 次 | 约 ¥0.65 元 | ~10 分钟 |
| **全部 5 个可学习 SOTA 全量从头重跑** | **~10,000 次** | **约 ¥3.25 元** | **约 50–60 分钟** |

---

## 4. 工程保障

* **绝不覆盖**：所有日志、模型权重与逐题结果全部重定向保存至当前仓库 `results/exp31_hotpotqa_sota/`，不修改、不覆盖 `GDesigner` 仓库任何文件；
* **按方法强断点续跑 + 实时进度打印**：5 个方法串行执行，每跑完 1 个立刻落盘并输出其 EM / F1 / Token，支持中断续跑；
* **最终产出**：`docs/experiments/EXP_31_HOTPOTQA_FULL_12METHODS_REPORT.md`。
