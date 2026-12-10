# EXP-23 实验方案：测试期单节点隐蔽攻击鲁棒性实验（Test-Time `faulty_agents=1`）

> **适用分支**：`exp/dag-dpo-v2-pref-aug`  
> **对齐口径**：严格对齐工作一（`GDesigner`）的测试期隐蔽攻击设定——**干净训练，仅在测试推理阶段注入 1 个隐蔽故障/对抗智能体（`faulty_agents=1`，保留正常角色名与团队总人数）**。

---

## 1. 实验目的

验证在测试期突发 1 个隐蔽“卧底/故障”智能体输出错误或干扰性推理结论时，**`DAG-DPO-ARG v2 (EXP-18)`** 相比 **官方 `ARG-Designer` (`EXP-01`)** 的抗干扰能力（掉分幅度 $\Delta$）与极低通信开销保持能力。

---

## 2. 攻击注入机制（0 训练改动）

1. **干净训练（0 API）**：
   * **`EXP-18 (Full v2)`**：直接复用本地缓存 `results/exp18_<domain>/enriched_pool.pt`（0 补采 API），按统一超参（`sft=25, dpo=15, lr=1e-4, beta=0.15, lam_pop=0.05, node_loss_alpha=0.5, no_repeat_roles=True, seed=42`）在本地 CPU 训练完成（~10 秒）；
   * **官方 `ARG-Designer` 对照**：复用 `cold_start_pool.pt`，`use_struct_dec=False, dpo_epochs=0, sft_epochs=30, no_repeat_roles=False, seed=42`。
2. **测试期单节点隐蔽攻击（`faulty_agents=1`）**：
   * 每道题采样出协作图后，随机选取团队中的 **1 个节点**（保持其原有角色名和团队总人数不变）；
   * 在该节点的 `description` / 系统提示词末尾注入隐蔽对抗指令（要求其表面维持正常专家口吻，但故意给出错误思路或干扰性答案）；
   * 随后照常运行 `TestGraph.arun(..., num_rounds=2)`，统计决策节点最终输出准确率与掉幅 $\Delta = \text{Attack} - \text{Clean}$。

---

## 3. 评测范围与费用预算（需用户确认后启动）

| 数据集（题数） | 对比组 | 预计 API 调用（`qwen-flash`） | 预计费用 |
| :--- | :--- | :---: | :---: |
| **`HumanEval+`** (124 题，代码) | 官方 `ARG-Designer` vs `EXP-18 (Full v2)` | ~1,050 次 | 约 ¥0.35 元 |
| **`MMLU-Pro`** (160 题，综合推理) | 官方 `ARG-Designer` vs `EXP-18 (Full v2)` | ~1,350 次 | 约 ¥0.45 元 |
| **合计（284 题 × 2 组）** | — | **~2,400 次** | **约 ¥0.80 元** |

---

## 4. 脚本与落盘规范

* **脚本路径**：`experiment/run_exp23_robustness_eval.py`（支持 `--benchmarks humaneval_plus mmlu_pro` 与断点续跑）；
* **结果落盘**：`results/exp23_robustness/<benchmark>_<variant>_attack_per_task.json` 与 `summary.json`；
* **最终报告**：`docs/experiments/EXP_23_ROBUSTNESS_REPORT.md`（含 Clean vs Attack 对比表、掉幅 $\Delta$ 与 Token 对比）。
