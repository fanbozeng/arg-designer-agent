# EXP-22 实验方案：`DAG-DPO-ARG v2 (EXP-18)` 严格控制变量 5 域消融实验

> **适用分支**：`exp/dag-dpo-v2-pref-aug`  
> **实验目标**：在 `EXP-18`（5 域宏平均 `82.64%`、平均 `2.01` 节点、996 题 `0` 重复角色）**完全一致的统一超参与富偏好池条件**下，严格控制唯一自变量，补齐 5 域 996 题核心消融实验，产出可直接放进顶会论文的零争议主消融表。

---

## 1. 为什么必须做 EXP-22？（学术严谨性）

* 此前 `EXP-07` 的 `w/o M1` 与 `w/o M2` 是在 `v1` 条件（原 3 模板池、`node_loss_alpha=0.2`、无去重、`lam_pop=0.0`）下测得的；
* 如今最终主方法已升级为 **`EXP-18`（统一超参通吃 5 域：`sft=25, dpo=15, lr=1e-4, beta=0.15, lam_pop=0.05, node_loss_alpha=0.5, no_repeat_roles=True` + 语义/多温富偏好池）**；
* 为彻底堵死审稿人关于“消融组与最终 Full 组超参/数据池未对齐”的质疑，本实验固定 `EXP-18` 全部条件不变，逐一剥离单个模块并实测 5 域 996 题 Held-Out。

---

## 2. 严格锁死的共享条件（0 补采 API）

| 控制变量 | 锁死值（与 `EXP-18` 100% 一致） |
| :--- | :--- |
| **训练数据池** | 直接复用已永久缓存的 5 域 `results/exp18_<domain>/enriched_pool.pt`（**0 次补采 API**，全节点已带完整 `role_embedding`） |
| **训练超参（5 域统一）** | `sft_epochs=25`, `dpo_epochs=15`, `lr_sft=1e-4`, `lr_dpo=1e-4`, `beta=0.15`, `lam_pop=0.05`, `node_loss_alpha=0.5`, `seed=42` |
| **推理与判分环境** | `qwen-flash`, `LLM_TEMPERATURE=1.0`, `ENABLE_THINKING=false`, `LLM_MAX_TOKENS=1000`, `num_rounds=2` |
| **评测集（全量 996 题）** | `HumanEval+` (124), `MBPP+` (338), `HotpotQA` (160), `AQuA` (214), `MMLU-Pro` (160) |

---

## 3. 消融实验矩阵

| 消融行 | 唯一改动（自变量） | 是否需新跑 | 说明 |
| :--- | :--- | :---: | :--- |
| **Row 1: `Full (EXP-18)`** | 无（M1 + M2 + M3 全开） | **已有** | 5 域宏平均 **`82.64%`**，`2.01` 节点，`0` 重复角色 |
| **Row 2: `w/o M1 (1D GRU)`** | `use_struct_dec = False` | **必跑** | 验证 `StructDec (F-DAGNN + OrthoCov)` 在统一 v2 口径下的独立贡献 |
| **Row 3: `w/o M2 (SFT-only)`** | `dpo_epochs = 0`（关闭 Graph-DPO） | **必跑** | 验证 `Cost-Aware Graph-DPO` 在富偏好池上的独立贡献 |
| **Row 4: `w/o Enriched Pool`（去合成图）** | 退回原 3 模板 `cold_start_pool.pt`（其余超参与去重全同） | **必跑** | 严格控制唯一变量，验证“语义+多温合成数据图”本身的独立贡献 |
| **Row 5: `w/o Dedup`（去推理去重）** | 复用 `EXP-18` 权重，推理设 `no_repeat_roles = False` | **可选** | 0 重训，在 `MBPP+` + `MMLU-Pro` 上验证正交无放回解码的独立贡献 |
| **Row 6: `w/o ALL` (`EXP-01`)** | 官方 `ARG-Designer` | **已有** | `80.40%` / `4.08` 节点，总基线 |

*(注：`node_loss_alpha = 0.5` vs `0.2` 的梯度机制消融已在 `EXP-21` 完成 36 次 0-API 本地实测，可直接作为机制分析图表并入论文，无需重复消耗 API。)*

---

## 4. 费用与时间预算（需用户确认后开跑）

| 执行范围 | 覆盖题量 | 预计 API 调用（`qwen-flash`） | 预计费用 | 预计耗时 |
| :--- | :---: | :---: | :---: | :---: |
| **必跑：Row 2 (`w/o M1`) + Row 3 (`w/o M2`) + Row 4 (`w/o Enriched Pool`) 全 5 域** | `996 × 3 = 2,988` 题 | ~12,800 次 | **约 ¥4.20 元** | 70–90 分钟 |
| **可选：Row 5 (`w/o Dedup`) 在 `MBPP+` & `MMLU-Pro`** | `338 + 160 = 498` 题 | ~2,200 次 | **约 ¥0.75 元** | 15–20 分钟 |

---

## 5. 脚本设计与落盘规范

1. **脚本路径**：`experiment/run_exp22_v2_unified_ablation.py`
   * 支持 `--benchmarks humaneval_plus mbpp_plus hotpotqa aqua mmlu_pro` 与 `--variants wo_m1 wo_m2 wo_enriched_pool wo_dedup`；
   * **强断点续跑**：每个 `(benchmark, variant)` 跑完立刻落盘 `results/exp22_ablation/<benchmark>_<variant>_per_task.json` 与 `summary.json`，已存在文件自动跳过，防中途断电/关机丢进度；
   * **严格复现**：每个变体前调用 `set_random_seed(42)` 再实例化模型，避免跨变体随机数串味。
2. **最终产出**：
   * 逐题明细与汇总：`results/exp22_ablation/summary.json`；
   * 最终论文级实验报告：`docs/experiments/EXP_22_V2_UNIFIED_ABLATION_REPORT.md`（含 5 域逐域指标表 + 5 域宏平均 + 平均节点 + 重复角色数）。
