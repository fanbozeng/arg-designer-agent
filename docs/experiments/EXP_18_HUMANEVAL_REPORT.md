# EXP-18 实验报告：`HumanEval+` 角色去重 + 语义对口多温富偏好池试点

> **分支**：`exp/dag-dpo-v2-pref-aug`  
> **脚本**：[run_exp18_humaneval_pilot.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp18_humaneval_pilot.py)  
> **结果文件**：[summary.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp18_humaneval_plus/summary.json)、[humaneval_plus_exp18_per_task.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp18_humaneval_plus/humaneval_plus_exp18_per_task.json)

---

## 1. 核心结果对比（`HumanEval+` 124 题 Held-Out）

| 版本 | Pass@1 (正确/总数) | 平均节点数 | 重复角色题数 |
| :--- | :---: | :---: | :---: |
| 官方 `ARG-Designer` (`EXP-01`) | `89.52%` | 4.23 | - |
| `EXP-07 v1`（基准上限） | **`90.32%`** (112/124) | 2.00 | - |
| `EXP-16 v2`（`lam_pop=0.5`） | `83.87%` (104/124) | 2.00 | - |
| `EXP-19 v2`（`EXP-17` 参数） | `85.48%` (106/124) | 2.03 | - |
| `EXP-18`（修 `role_embedding` 前） | `87.90%` (109/124) | 2.00 | 0 |
| **`EXP-18`（修 `role_embedding` 后）** | **`90.32%` (112/124)** | **2.00** | **0** |

---

## 2. 关键指标变化

1. **偏好池扩充**：为原 30 题新增 **+141 张**无重复角色候选图，总偏好对从 `33` 增至 `143`，主轨纠错对从 `4` 增至 `7`。
2. **跨种子稳定性彻底恢复**：`seed ∈ {42, 43, 44}` 本地 30 题采样全部稳定收敛于 `avg_nodes = 2.00, max_nodes = 2, dup_tasks = 0`。
3. **Held-Out 追平 `v1` 上限并超越官方**：修掉 `nx_from_chain_roles` 漏写 `role_embedding` 的 Bug 后，Pass@1 从 `87.90%` 直接跃升至 **`90.32%`（112/124）**，相比 `EXP-19` 提升 **+4.84 个百分点**，全面超越官方 `ARG-Designer`（`89.52%`）并追平 `EXP-07 v1`（`90.32%`），且 3 个随机种子全部 0 重复角色、0 节点逃逸。
