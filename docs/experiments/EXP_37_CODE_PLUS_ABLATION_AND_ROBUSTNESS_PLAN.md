# EXP-37 实验方案：基于 `EXP-36` 的代码域严格 `EvalPlus Plus` 鲁棒性与消融补全

## 1. 实验目标

在 `EXP-36` 中，我们通过「清理污染角色池（对齐官方 5 个干净角色）+ 30 题训练集 `EvalPlus Plus` 对齐偏好池」，在官方严格 `EvalPlus Plus` 尺子下实现双代码基准全面反超：
- **`HumanEval+` (124)**：**`87.10%`**（超官方原生 `84.68%` `+2.42%`，超工作一 `GDesigner 85.48%` `+1.62%`，**全表 #1**）
- **`MBPP+` (338)**：**`72.19%`**（超官方原生 `71.89%`，超工作一 `GDesigner 70.12%` `+2.07%`，**MAS #1**）

本实验（`EXP-37`）旨在**0 训练 API**的前提下，仅针对 **`HumanEval+` (124)** 与 **`MBPP+` (338)** 两个代码数据集，用与 `EXP-36` **100% 相同的官方 Strict `EvalPlus Plus` 尺子**补齐**鲁棒性实验**与**消融实验**；其余 3 个数据集（`MMLU-Pro`、`AQuA`、`HotpotQA`）已在 `EXP-35` 源码审计中确认判分逻辑与工作一 100% 一致，直接沿用 `EXP-22` / `EXP-23B` 现成结果，无需重跑。

---

## 2. 实验分组与复现配置（0 训练 API，100% 复用现有模型与偏好池）

所有组统一测试口径：`qwen-flash`、`T=1.0`、`ENABLE_THINKING=false`、`max_tokens=1000`、`num_rounds=2`、`seed=42`，最终全量生成代码送官方 `evalplus.evaluate` 统一输出 **Base Pass@1** 与 **Strict Plus Pass@1**。

### 模块 A：鲁棒性实验（先跑，测试期 `faulty_agents=1` 隐蔽投毒攻击）
Clean 基线已全部现成（`EXP-36`: `87.10% / 72.19%`；官方原生: `84.68% / 71.89%`），仅补跑 2 组 Attack：

| 组别 | 模型权重来源（0 训练 API） | 采样模式 | 攻击注入 |
| :--- | :--- | :---: | :--- |
| **`exp36_attack`** | 直接加载 `results/exp36_code_plus_aligned/{bench}/exp36_model.pth` | `no_repeat_roles=True` | 随机 1 节点注入 `ADV_INJECTION` (`seed=42`) |
| **`official_native_attack`** | 直接加载 `results/exp01_recheck/{bench}_orig/argdesigner_work_{bench}_seed42/model/best_model.pth` | `no_repeat_roles=False` | 随机 1 节点注入 `ADV_INJECTION` (`seed=42`) |

### 模块 B：严格控制变量消融（后跑，3 组变体）
全部沿用 `EXP-18/36` 统一超参（`sft=25, lr=1e-4, beta=0.15, lam_pop=0.05, node_loss_alpha=0.5, no_repeat_roles=True, seed=42`），本地 CPU 数秒完成训练（0 训练 API）：

| 消融变体 | 偏好池来源（0 构造 API） | 核心改动 | 验证目标 |
| :--- | :--- | :--- | :--- |
| **`wo_m1`** | `results/exp36_code_plus_aligned/{bench}/enriched_pool.pt` | `use_struct_dec=False`（退回 1D GRU） | 验证 M1 `F-DAGNN + OrthoCov` 结构编码贡献 |
| **`wo_m2`** | `results/exp36_code_plus_aligned/{bench}/enriched_pool.pt` | `dpo_epochs=0`（仅 SFT，关 Graph-DPO） | 验证 M2 Cost-Aware Graph-DPO 对比优化贡献 |
| **`wo_enriched_pool`** | `results/pilot_dag_dpo_{bench}/cold_start_pool.pt` | 退回原生 3 模板 Base 冷启动池 | 验证「同题多解 + 干净 5 角色 Plus 偏好池」的完整净增益 |

---

## 3. 费用、耗时与工程保障

| 模块 | 题次 (`HE+ 124 + MBPP+ 338`) | 预计 API 调用 | 预计 Token | 预计费用 (RMB) | 预计耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **模块 A（鲁棒性 2 组）** | `2 × 462 = 924` | ~5,800 次 | ~4.2M | ~¥4.5–5.0 | ~10 分钟 |
| **模块 B（消融 3 组）** | `3 × 462 = 1,386` | ~8,700 次 | ~6.3M | ~¥6.0–7.0 | ~15 分钟 |
| **合计（5 组全量）** | **2,310 题次** | **~14,500 次** | **~10.5M** | **约 ¥10–12 元** | **约 25 分钟** |

- **严格隔离与断点续跑**：
  - 独立脚本：`experiment/run_exp37_code_plus_ablation_robustness.py`
  - 独立结果目录：`results/exp37_code_plus_ablation_robustness/<group>/`（绝不覆盖 `EXP-18/22/23/33/36` 任何历史文件）
  - 每完成 20 题实时保存 `samples.jsonl` 并打印进度、平均节点与耗时；每完成 1 组立刻运行官方 `evalplus.evaluate` 并写入汇总 `summary.json`。
- **预期产出**：实验完成后自动整理报告 `docs/experiments/EXP_37_CODE_PLUS_ABLATION_ROBUSTNESS_REPORT.md`，并与 `MMLU-Pro` / `AQuA` / `HotpotQA` 合并成整篇大论文 100% 口径统一的最终主表、消融表与鲁棒性表。
