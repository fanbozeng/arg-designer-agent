# EXP-23B 实验方案：官方原版 `ARG-Designer` 原生配置下的鲁棒性独立对照实验

> **适用分支**：`exp/dag-dpo-v2-pref-aug`  
> **核心原则**：彻底杜绝“拿我们的 3 模板池去训官方 `ARG-Designer`”的口径混用！官方 `ARG-Designer` 的 Clean 与 Attack 鲁棒性实验，**必须 100% 在官方原生配置（`run_unified_5benchmarks.py` 原生冷启动 + 原生 1D GRU + 原生 `min_nodes/max_nodes` + 原生无去重采样）下独立训练并测试**。

---

## 1. 为什么要重做官方对照？（严格学术红线）

* 此前 `EXP-23` 里的 `official` 对照复用的是我们的 3 模板 `cold_start_pool.pt`，导致官方对照平均节点被压到了 `2.25`（而真正原生官方 `ARG-Designer` 是 `4.08` 节点），属于口径不纯；
* 本方案要求：**官方 `ARG-Designer` 走 100% 原生训练与采样流程**，而 **我们的 `EXP-18 (Full v2)` 走 100% 我们的训练与采样流程**，两者都在**完全相同的测试期单节点隐蔽攻击（`faulty_agents=1`）**下公平比拼！

---

## 2. 官方原生配置 vs 我们的配置（各自 100% 原汁原味）

| 维度 | 官方 `ARG-Designer`（原生配置） | `DAG-DPO-ARG v2 (EXP-18)`（我们的方法） |
| :--- | :--- | :--- |
| **冷启动与训练流程** | 原生 `run_unified_5benchmarks.py` 全量冷启动与 SFT | 语义锚定 + 同源多温富偏好池（`enriched_pool.pt`） |
| **模型架构** | 原生 1D GRU（`use_struct_dec=False`） | `StructDec (F-DAGNN + OrthoCov)` |
| **训练目标** | 原生正样本 MLE（`dpo_epochs=0`, `node_loss_alpha=0.2`） | `Cost-Aware Graph-DPO`（`node_loss_alpha=0.5, lam_pop=0.05`） |
| **推理采样** | 原生有放回采样（`no_repeat_roles=False`） | 正交无放回采样（`no_repeat_roles=True`） |
| **测试期攻击注入** | **完全一致**：`faulty_agents=1`（随机选 1 个节点注入隐蔽对抗指令，保留角色名与节点数） | **完全一致**：`faulty_agents=1` |

---

## 3. 待跑的 4 组完整鲁棒性评测矩阵（官方原生 Clean 与 Attack 全部重跑对齐）

*(注：为彻底消除任何历史环境漂移，官方原生 `ARG-Designer` 在 4 个域上全部用 `run_unified_5benchmarks.py` **重新训练原生 `best_model.pth`**，并由同一个原生模型依次跑出 **官方原生 Clean** 与 **官方原生 Attack（`faulty_agents=1`）**，与 `EXP-18` 形成 100% 同期、同底座公平对比。)*

| 数据集（题数） | 官方原生 Clean（重跑） | 官方原生 Attack（重跑） | `EXP-18` Clean（已有） | `EXP-18` Attack |
| :--- | :---: | :---: | :---: | :---: |
| **`HumanEval+`** (124) | **本次原生重跑**（正在进行） | **本次原生重跑** | `90.32%` (`2.00` 节点) | **`89.52%`**（已有，掉幅 `-0.80%`） |
| **`MMLU-Pro`** (160) | **本次原生重跑** | **本次原生重跑** | `76.88%` (`2.01` 节点) | **`75.62%`**（已有，掉幅 `-1.26%`） |
| **`AQuA`** (214) | **本次原生重跑** | **本次原生重跑** | `88.32%` (`2.00` 节点) | **本次补跑** |
| **`MBPP+`** (338) | **本次原生重跑** | **本次原生重跑** | `84.62%` (`2.04` 节点) | **本次补跑** |

---

## 4. 预计 API 调用与费用预算（需用户确认后再启动）

* **方案 1（2 域精简版：`HumanEval+` + `MMLU-Pro` 官方原生 Clean & Attack 重跑）**：
  * `HumanEval+` (124) + `MMLU-Pro` (160) 原生全量训练 + Clean + Attack：约 **5,200 次 API**，约 **¥1.75 元**（~35 分钟）。
* **方案 2（4 域全量版：`HumanEval+` + `MMLU-Pro` + `AQuA` + `MBPP+` 官方原生 Clean & Attack 全重跑 + `EXP-18` 补齐 `AQuA` & `MBPP+` Attack）**：
  * 约 **19,500 次 API**，约 **¥6.50 元**（~90–120 分钟，支持断点续跑）。

---

## 5. 执行与落盘规范

1. 在官方原生脚本 `run_unified_5benchmarks.py` 训练完成后保存原生模型权重 `official_model.pt`（或直接复用原生训练流程）；
2. 新建 `experiment/run_exp23b_official_robustness.py`，严格加载**官方原生模型**注入 `faulty_agents=1` 并评测，逐题落盘至 `results/exp23b_official_robustness/`；
3. 将最终纯净对比表写入 `docs/experiments/EXP_23_ROBUSTNESS_REPORT.md`，彻底替换此前混用 3 模板池的对照行。
