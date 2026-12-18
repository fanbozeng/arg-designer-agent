# EXP-65 实验前对齐文档：2026 顶会 SOTA 基线（`OFA-MAS` WWW'26 + `TopoDIM` ACL'26）双域小范围试点对齐（`HumanEval+` & `MMLU-Pro`）

> **状态**：待用户审阅确认（严格遵守 `AGENTS.md` 第 4 节规范，先写对齐文档、确认后再运行，当前 0 API 消耗）  
> **撰写日期**：2026-12-18

---

## 1. 分支与脚本规划
- **当前 Git 分支**：`exp/dag-dpo-v2-pref-aug`（基于 `HEAD 11421cf`）
- **本地原始官方仓库（零破坏、只读引用）**：
  - `OFA-MAS`（WWW 2026）：`/Users/caobenhui/Documents/01工作/项目学习/OFA-MAS-main`
  - `TopoDIM`（ACL 2026）：`/Users/caobenhui/Documents/01工作/项目学习/TopoDIM-main`
- **计划新建统一对齐运行脚本**：
  - `experiment/run_exp65a_ofamas_pilot.py`（子实验 65A：`OFA-MAS` WWW'26 本地 3 阶段 CPU 训练 + 双域 Held-Out 评测）
  - `experiment/run_exp65b_topodim_pilot.py`（子实验 65B：`TopoDIM` ACL'26 R-GCN 异构策略训练 + 双域 Held-Out 评测）

---

## 2. 数据集、切分口径与评判标准（100% 严格防泄题）

| 数据集 | 训练集（严格前 40 题） | Held-Out 测试集 | 官方评判标准 |
| :--- | :---: | :---: | :--- |
| **`HumanEval+`** | 前 **40 题** (`HumanEval/0..39`) | 后 **124 题** (`HumanEval/40..163`) | Official `EvalPlus` **Strict Plus Pass@1** (+ Base Pass@1) + 精确 Token + 节点数 + 重复角色 |
| **`MMLU-Pro`** | 前 **40 题** | 后 **160 题** | Official 10 选 1 Exact Choice Accuracy + 精确 Token + 节点数 + 重复角色 |

---

## 3. 方法还原口径与 API 配置

- **主力 LLM**：`qwen-flash`
- **API 端点（`BASE_URL`）**：`https://ws-bjx663zx7bwrmebc.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`（仅从 `.env` 读取）
- **统一受控参数**：`temperature = 1.0`、`enable_thinking = false`、`max_tokens = 1000`、`seed = 42`
- **子实验 65A：`OFA-MAS`（WWW 2026）忠实还原**：
  1. 使用官方自带 `llm_generated_ofa_data.jsonl`（1,031 条图）在本地 CPU 完成 Stage 1（无条件预训练）与 Stage 2（条件 MoE 预训练）——**0 API 消耗**；
  2. 使用我们已有 `results/5domain_baseline/argdesigner_work_{benchmark}_seed42/cold_start/` 中前 40 题成功执行图完成 Stage 3 域微调——**0 额外训练 API**；
  3. 推理期调用 `OFAModel.sample(task_query_embedding, max_nodes=6)` 生成图，经统一 `TestGraph`（`num_rounds=2`）在 Held-Out 上评测，并记录精确 Token、节点数与重复角色数。
- **子实验 65B：`TopoDIM`（ACL 2026）忠实还原**：
  1. 完整保留 `TopoDIM` 原生异构 R-GCN 策略网络（`Graph`、`diversity_weight=0.8`、`entropy_weight=0.01`、`use_temperature_annealing=True`、`agent_nums=5`、`num_rounds=1`）；
  2. 通过轻量适配器将其 LLM 调用接入 `qwen-flash`（绕过本地 `ollama` 依赖）并接入统一全局 Token 计数器；
  3. 严格在前 40 道训练题上执行 `num_iterations=10, batch_size=4`（恰好 40 题）策略训练，冻结后在 Held-Out 测试集上评测。

---

## 4. 预估 API 消耗与耗时
- **65A（`OFA-MAS` WWW'26 × 2 域）**：训练 0 API（CPU ~1–2 分钟）；推理约 **`2,400` 次** `qwen-flash` API（`HumanEval+` ~1,100 + `MMLU-Pro` ~1,300），耗时约 **10 分钟**；
- **65B（`TopoDIM` ACL'26 × 2 域）**：训练+推理约 **`2,200` 次** `qwen-flash` API（`HumanEval+` ~984 + `MMLU-Pro` ~1,200），耗时约 **10 分钟**；
- **两子实验并行执行合计**：约 **`4,600` 次** `qwen-flash` API，总耗时约 **12–15 分钟**。

---

## 5. 产物保存路径（不入 Git 库）
- `results/exp65_2026_baselines_pilot/ofamas/`（`summary.json`、`humaneval_plus/`、`mmlu_pro/`）
- `results/exp65_2026_baselines_pilot/topodim/`（`summary.json`、`humaneval_plus/`、`mmlu_pro/`）
- **实验报告（完成后入库）**：`docs/experiments/EXP_65_2026_BASELINES_OFAMAS_TOPODIM_PILOT_REPORT.md`
