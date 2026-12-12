# EXP-32 实验配置：`AQuA` 语义破平局正样本选择 + 屏蔽 `Fake` 假专家（冲击 `90%+`）

> **适用分支**：`exp/dag-dpo-v2-pref-aug`  
> **根因针对**：`EXP-18`（`88.32%`）与 `EXP-28`（`87.85%`）在 `AQuA` 上 96%+ 的错题都派了 `Critic + Historian` 或 `Fake + Doctor`，0 个 `Mathematician`；而缓存池 `results/exp28_from_scratch/aqua/enriched_pool.pt` 里已经包含大量 2 节点满分 `Mathematician` 组合。

---

## 1. 精准改动（0 补采 API，统一超参不变）

| 项目 | 配置详情 |
| :--- | :--- |
| **复用数据池** | `results/exp28_from_scratch/aqua/enriched_pool.pt`（**0 次补采 API**，全节点带完整 `role_embedding`） |
| **SFT 破平局规则** | 过滤含 `Fake` 假专家的候选图；在 `score` 与最小节点数（2 节点）均打平时，按**题干-角色平均余弦相似度**选最对口组合（让 `Mathematician / Programmer` 成为 SFT 主导先验） |
| **推理屏蔽 `Fake`** | 推理开启 `no_repeat_roles=True`，并屏蔽 `Fake` 假专家 |
| **训练超参（统一不变）** | `sft=25, dpo=15, lr=1e-4, beta=0.15, lam_pop=0.05, node_loss_alpha=0.5, seed=42` |
| **前置 0-API 验货** | 训完先在本地检查 30 题采样结果：确认 `avg_nodes ≈ 2.00` 且 `Mathematician` 成为主力角色，再启动 214 题 Held-Out 评测 |

---

## 2. 预计费用与时间预算（需用户确认后开跑）

* **评测范围**：`AQuA` 214 题 Held-Out（`qwen-flash`, `T=1.0`, `max_tokens=1000`, `num_rounds=2`）
* **预计 API 与费用**：约 **850 次 `qwen-flash` API 调用，约 ¥0.28 元**（约 8 分钟）
* **独立目录与断点**：保存至 `results/exp32_aqua_math_roles/`（绝不覆盖旧结果），每 20 题实时打印进度与落盘。
