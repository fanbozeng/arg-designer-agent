# EXP-18 实验报告：`MBPP+` 角色去重 + 语义对口多温富偏好池试点

> **分支**：`exp/dag-dpo-v2-pref-aug`  
> **脚本**：[run_exp18_mbpp_pilot.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp18_mbpp_pilot.py)  
> **结果文件**：[summary.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp18_mbpp_plus/summary.json)、[mbpp_plus_exp18_per_task.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp18_mbpp_plus/mbpp_plus_exp18_per_task.json)

---

## 1. 核心结果对比（`MBPP+` 338 题 Held-Out）

| 版本 | Pass@1 (正确/总数) | 平均节点数 | 重复角色题数 |
| :--- | :---: | :---: | :---: |
| 官方 `ARG-Designer` (`EXP-01`) | `79.29%` | 4.33 | - |
| `EXP-07 v1`（基准上限） | **`85.50%`** | - | - |
| `EXP-16 v2`（`lam_pop=0.5`） | `84.91%` (287/338) | 2.00 | - |
| `EXP-19 v2`（`EXP-17` 参数） | `84.62%` (286/338) | 5.00 (`5× Programming Expert`) | 338 |
| **`EXP-18 MBPP+`（本次试点）** | **`84.62%` (286/338)** | **2.04** | **0** |

---

## 2. 关键观察

1. **彻底治好 5 节点复读机暴走**：`EXP-19` 在 `MBPP+` 上全部暴走成 `5.00` 节点且 338 题 100% 重复角色；`EXP-18` 开启 `no_repeat_roles=True` + `node_loss_alpha=0.5` 后，3 个随机种子全部稳稳收敛（`avg_nodes = 2.13 / 2.10 / 2.00`），**Held-Out 338 题 0 重复角色**，Token 消耗大幅下降。
2. **准确率稳在 `84.62%`**：大幅超过官方 `ARG-Designer`（`79.29%`，**+5.33 个百分点**），与 `EXP-07 v1`（`85.50%`）仅差 3 题。
