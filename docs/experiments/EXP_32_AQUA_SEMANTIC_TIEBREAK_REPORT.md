# EXP-32 实验报告：`AQuA` 语义破平局正样本选择 + 去 `Fake`（突破 `90.19%`）

> **分支**：`exp/dag-dpo-v2-pref-aug`  
> **脚本**：[run_exp32_aqua_semantic_tiebreak.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp32_aqua_semantic_tiebreak.py)  
> **结果文件**：[summary.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp32_aqua_math_roles/summary.json)

---

## 1. `AQuA`（214 题 Held-Out）对比结果

| 方法 | 准确率 (正确/总数) | 平均节点 | 重复角色 |
| :--- | :---: | :---: | :---: |
| 官方原生 `ARG-Designer` (`EXP-23B`) | `86.92%` (186/214) | `3.05` | — |
| `EXP-18`（极简省钱版） | `88.32%` (189/214) | **`2.00`** | `0` |
| 工作一 `GDesigner (Ours)` | `89.25%` (191/214) | — | — |
| **`EXP-32`（语义破平局 + 去 `Fake`）** | **`90.19%` (193/214)** | `5.00` | **`0`** |

---

## 2. 核心结论

* 过滤 `Fake` 角色并按题干-角色余弦相似度破平局后，SFT 正样本中含 `Mathematician` 的比例大幅提升（`Mathematician + Programmer` 占 16 题），`AQuA` 214 题 Held-Out 准确率直接从 `88.32%` 跃升至 **`90.19%`（193/214，+1.87%）**，超越工作一 `GDesigner (89.25%)` 与所有主流多智能体基线，且保持 **0 重复角色**。
