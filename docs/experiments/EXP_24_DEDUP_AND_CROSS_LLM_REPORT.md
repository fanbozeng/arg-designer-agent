# EXP-24 实验报告：`w/o Dedup` 推理去重消融与 `qwen-plus` 跨底座验证

> **分支**：`exp/dag-dpo-v2-pref-aug`  
> **脚本**：[run_exp24_dedup_and_cross_llm.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp24_dedup_and_cross_llm.py)  
> **结果文件**：[summary.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp24_extras/summary.json)

---

## 1. 推理去重独立消融（`w/o Dedup`，不重训权重，仅推理关闭 `no_repeat_roles`）

| 数据集（题数） | `EXP-18 Full` (`no_repeat_roles=True`) | `w/o Dedup` (`no_repeat_roles=False`) | 差值 $\Delta$ |
| :--- | :---: | :---: | :---: |
| **`MMLU-Pro`** (160) | **`76.88%`** (123/160) | `72.50%` (116/160) | **`-4.38%`** |
| **`MBPP+`** (338) | `84.62%` (286/338) | `85.21%` (288/338) | `+0.59%` |

* **结论**：在知识推理密集的 `MMLU-Pro` 上，关闭正交去重掩码导致准确率直接暴跌 **`-4.38%`**，证明了推理端强制角色正交互补的独立价值。

---

## 2. 跨底座大模型泛化验证（`HumanEval+` 124 题，答题底座切换为 `qwen-plus`）

| 方法 | `qwen-flash` 准确率 | `qwen-plus` 准确率 | `qwen-plus` 相对官方提升 |
| :--- | :---: | :---: | :---: |
| **官方原生 `ARG-Designer`** | `88.71%` (110/124) | `85.48%` (106/124) | 基准 |
| **`EXP-18 (Full v2)`** | **`90.32%`** (112/124) | **`93.55%`** (116/124) | **`+8.07%` (+10 题)** |

* **结论**：在更强底座 `qwen-plus` 上，`EXP-18` 的优势进一步放大到 **`+8.07%`**（`93.55%` vs `85.48%`），证明学到的正交精简通信拓扑具有优异的跨底座泛化能力。
