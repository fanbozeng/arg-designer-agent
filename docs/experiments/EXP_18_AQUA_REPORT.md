# EXP-18 实验报告：`AQuA` 角色去重 + 语义对口多温富偏好池试点

> **分支**：`exp/dag-dpo-v2-pref-aug`  
> **脚本**：[run_exp18_aqua_pilot.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp18_aqua_pilot.py)  
> **结果文件**：[summary.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp18_aqua/summary.json)、[aqua_exp18_per_task.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp18_aqua/aqua_exp18_per_task.json)

---

## 1. 核心结果对比（`AQuA` 214 题 Held-Out）

| 版本 | 准确率 (正确/总数) | 平均节点数 | 重复角色题数 |
| :--- | :---: | :---: | :---: |
| 官方 `ARG-Designer` (`EXP-01`) | `88.32%` | 3.71 | - |
| `EXP-07 v1`（基准上限） | **`90.19%`** | - | - |
| `EXP-16 v2`（`lam_pop=0.5`） | `84.11%` (180/214) | 2.00 | - |
| `EXP-19 v2`（`EXP-17` 参数） | `86.92%` (186/214) | 2.00 | - |
| `EXP-18 AQuA`（修 `role_embedding` 前） | `87.85%` (188/214) | 2.07 | 0 |
| **`EXP-18 AQuA`（修 `role_embedding` 后）** | **`88.32%` (189/214)** | **2.00** | **0** |

---

## 2. 关键观察

1. **偏好池扩充与稳定性**：为原 30 题新增 **+141 张**无重复角色候选图，总偏好对从 `39` 增至 `129`（主轨纠错对从 `2` 增至 `5`）；3 个随机种子全部稳定收敛（`avg_nodes = 2.30 / 2.00 / 2.03`, `0` 重复角色）。
2. **Held-Out 持续回升并追平官方**：修掉 `role_embedding` Bug 后，准确率从 `87.85%` 进一步升至 **`88.32%`（189/214）**，相比 `EXP-16` 提升 **+4.21 个百分点**、相比 `EXP-19` 提升 **+1.40 个百分点**，追平官方 `ARG-Designer`（`88.32%`），且平均节点数从 `3.71` 降至 **`2.00`**（0 重复角色）。
3. **残余惯性**：214 题中仍有 **191 题**（89.3%）生成了 `('Critic', 'Historian')`，说明原 30 题冷启动池里的 `Critic + Historian` 惯性在 SFT 阶段依然主导了第一步角色选择。
