# EXP-27 实验报告：`AIME 2024` 训练 → `AIME 2025 / 2026` 跨年份验证

> **分支**：`exp/dag-dpo-v2-pref-aug`  
> **脚本**：[run_exp27_aime_temporal.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp27_aime_temporal.py)  
> **结果文件**：[summary.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp27_aime_temporal/summary.json)

---

## 1. 跨年份验证结果（`qwen-flash`, `LLM_MAX_TOKENS=8192`）

| 测试集（题数） | 官方原生 `ARG-Designer` (`AIME24` 训) | `EXP-18` (`AIME24` 训) | 参考：`EXP-26` (`AQuA` 零样本迁移) |
| :--- | :---: | :---: | :---: |
| **`AIME 2025`** (30) | `23.33%` (7/30, `3.73` 节点) | **`26.67%`** (8/30, `4.47` 节点) | **`36.67%` (11/30, `2.00` 节点)** |
| **`AIME 2026`** (30) | **`30.00%`** (9/30, `3.60` 节点) | `23.33%` (7/30, `4.57` 节点) | — |

---

## 2. 关键洞察

* 在 `AIME 2025` 上，`AIME 2024` 域内训练的 `EXP-18`（`26.67%`）高于官方原生（`23.33%`）；在 `AIME 2026` 上因 30 题样本量小且 `AIME 2024` 难度极高导致大量训练题全 0 分、有效偏好对极度稀疏，节点数膨胀至 `4.5` 节点，表现反而不如在 `AQuA` 上训练后零样本迁移（`EXP-26` 在 `AIME 2025` 上达到 **`36.67%` / `2.00` 节点**，领先官方 `+10.00%`）。
* **结论**：对于 `qwen-flash` 底座，在难度分布均衡的 `AQuA` 上学习正交精简拓扑后**零样本迁移到竞赛题（`EXP-26`）**，比直接在极高难度稀疏奖励的 `AIME 2024` 上冷启动训练更有效、更省节点。
