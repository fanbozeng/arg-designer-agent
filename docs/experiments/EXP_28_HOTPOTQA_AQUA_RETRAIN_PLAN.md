# EXP-28 实验方案：`HotpotQA` 与 `AQuA` 从头重训与全量复测（最新 `EXP-18` 方法）

> **适用分支**：`exp/dag-dpo-v2-pref-aug`  
> **目标域**：`HotpotQA`（160 题，上次 EM `56.25%` / F1 `73.07%`）与 `AQuA`（214 题，上次 `88.32%`）  
> **核心目的**：严格按最新完整方法（`StructDec + Cost-Aware Graph-DPO + 语义/多温富偏好池 + 正交无放回解码 no_repeat_roles=True + 50-50 梯度均衡`）从头重新训练并全量评测，核验这两个域的真实稳定上限，且绝不覆盖任何已有历史数据。

---

## 1. 训练与评测配置（100% 从零开始，不复用任何旧缓存）

* **从零采集富偏好池（不复用旧 `cold_start_pool.pt` 或 `enriched_pool.pt`）**：
  1. 在原 30 道训练题上，从零重新执行 3 个基础模板（`Chain-2 / Chain-3 / Star-4`）并真实判分；
  2. 在此基础上 SFT 预热后，从零重新采集 **5 张无重复角色新图**（2 张语义锚定图 + 3 张 `T ∈ {0.8, 1.1, 1.4}` 多温探索图，全节点带完整 `role_embedding`）并真实判分；
  3. 全新偏好池独立保存至 `results/exp28_from_scratch/<domain>/enriched_pool.pt`（绝不覆盖历史目录）。
* **最新统一方法配置**：
  * `use_struct_dec=True`, `node_loss_alpha=0.5`, `no_repeat_roles=True`
  * `sft_epochs=25`, `dpo_epochs=15`, `lr_sft=1e-4`, `lr_dpo=1e-4`, `beta=0.15`, `lam_pop=0.05`, `seed=42`
* **评测环境**：`qwen-flash`, `LLM_TEMPERATURE=1.0`, `ENABLE_THINKING=false`, `LLM_MAX_TOKENS=1000`, `num_rounds=2`。

---

## 2. 预计 API 调用与费用预算（需用户确认后开跑）

| 执行范围（100% 从零采集 + 训练 + 评测） | 题数 | 预计 API 调用（`qwen-flash`） | 预计费用 | 预计耗时 |
| :--- | :---: | :---: | :---: | :---: |
| **`HotpotQA` 从零全流程**（30 题×8 图 + 160 题评测） | 30 训 + 160 测 | ~1,650 次 | 约 ¥0.55 元 | ~16 分钟 |
| **`AQuA` 从零全流程**（30 题×8 图 + 214 题评测） | 30 训 + 214 测 | ~1,850 次 | 约 ¥0.60 元 | ~18 分钟 |
| **合计（2 域 100% 从零重跑）** | **60 训 + 374 测** | **~3,500 次** | **约 ¥1.15 元** | **~34 分钟** |

---

## 3. 工程与落盘规范

* **脚本路径**：`experiment/run_exp28_hotpotqa_aqua_retrain.py`（带每 10/20 题实时进度打印 + 强断点续跑）；
* **独立隔离目录**：所有新池与结果保存至 `results/exp28_from_scratch/`，绝不覆盖 `results/exp18_hotpotqa/` 或 `results/exp18_aqua/`；
* **最终报告**：`docs/experiments/EXP_28_HOTPOTQA_AQUA_RETRAIN_REPORT.md`（与此前 `EXP-18` 结果逐项对比）。
