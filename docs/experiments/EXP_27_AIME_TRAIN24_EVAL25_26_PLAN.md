# EXP-27 实验方案：`AIME 2024` 训练 → `AIME 2025 / 2026` 跨年份数学竞赛验证（`EXP-18` vs 官方原生 `ARG-Designer`）

> **适用分支**：`exp/dag-dpo-v2-pref-aug`  
> **核心价值**：严格按**时间切分（Temporal Split）**构造零数据泄露的超高难度数学竞赛评测：用 `AIME 2024`（30 题）作为训练集，在 `AIME 2025`（30 题）与 `AIME 2026`（30 题，若公开可用）上进行严格域内/跨年份评测，正面对比 **官方原生 `ARG-Designer`** 与 **`DAG-DPO-ARG v2 (EXP-18)`**。

---

## 1. 数据准备与现状核对

| 数据集 | 用途 | 题数 | 本地状态 |
| :--- | :--- | :---: | :--- |
| **`AIME 2024`** | 训练集（冷启动 + 偏好池） | `30` | 待拉取（`HuggingFaceH4/aime_2024` → `datasets/math_hard/aime2024.jsonl`） |
| **`AIME 2025`** | 验证/测试集 1 | `30` | **本地已有**（`datasets/math_hard/aime2025.jsonl`） |
| **`AIME 2026`** | 验证/测试集 2 | `30` | 待检索 HuggingFace 公开版本（若无公开整理版，可由用户提供或用本地现成的 `MATH-500 Level 5` 134 题替代） |

---

## 2. 严格公平对比设计（100% 各自原生流程）

| 维度 | 官方原生 `ARG-Designer` | **`DAG-DPO-ARG v2 (EXP-18)`** |
| :--- | :--- | :--- |
| **训练题目** | 锁死相同的 `AIME 2024` 30 题 | 锁死相同的 `AIME 2024` 30 题（0 新增题目） |
| **冷启动与训练** | 原生 `Chain-3 / Star-4 / FullConnected-5` 冷启动 + 1D GRU + 40 轮 SFT | 3 模板 + **语义锚定 (2 张) + 同源多温去重探索 (3 张)** + `StructDec` + `Cost-Aware Graph-DPO` (`sft=25, dpo=15, beta=0.15, lam_pop=0.05, node_loss_alpha=0.5`) |
| **推理采样** | 原生有放回采样（`no_repeat_roles=False`） | 正交无放回采样（`no_repeat_roles=True`） |
| **答题模板与底座** | 统一 `qwen-flash`、`T=1.0`、`ENABLE_THINKING=false`、`LLM_MAX_TOKENS=8192`、开放填空 `domain='hotpotqa'` + `\boxed{}` 整数提取 | **完全一致** |

---

## 3. 预计 API 调用与费用预算（需用户确认后执行）

| 阶段 | 范围 | 预计 API 调用（`qwen-flash`） | 预计费用 |
| :--- | :--- | :---: | :---: |
| **Step 1：数据拉取与格式校验** | 拉取 `AIME 2024` / 检查 `AIME 2026` | `0` 次 | **¥0** |
| **Step 2：双方法 `AIME 2024` 训练期冷启动与补采** | 官方原生 30 题 + `EXP-18` 30 题（3 模板 + 5 合成图） | ~1,400 次 | 约 **¥0.50 元** |
| **Step 3：`AIME 2025` (30 题) + `AIME 2026` (30 题) 双方法评测** | 共 60 题 × 2 组 = 120 题次 | ~600 次 | 约 **¥0.25 元** |
| **总计** | — | **~2,000 次** | **约 ¥0.75 元**（约 25–35 分钟） |

---

## 4. 工程落盘与断点续跑规范

* **脚本路径**：`experiment/run_exp27_aime_temporal.py`（支持每 10 题实时进度打印 + 强断点续跑，缓存路径 `results/exp27_aime_temporal/`）；
* **不污染任何已有结果**：所有训练池、模型权重与逐题结果均独立存放于 `results/exp27_aime_temporal/`；
* **最终报告**：`docs/experiments/EXP_27_AIME_TEMPORAL_REPORT.md`（含 `AIME 2025`、`AIME 2026` 准确率、平均节点数与零样本 `EXP-26` 对比）。
