# EXP-66 实验前对齐文档：补齐 2026 顶会 SOTA 基线（`OFA-MAS` WWW'26 + `TopoDIM` ACL'26）其余 3 域（升格全量 5 域 996 题）

> **状态**：已获用户确认（“1 补齐都”），严格遵守 `AGENTS.md` 第 4 节规范  
> **撰写日期**：2026-12-18

---

## 1. 分支与代码版本
- **当前 Git 分支**：`exp/dag-dpo-v2-pref-aug`（基于 `HEAD 11421cf`）
- **延续自 `EXP-65`**：`HumanEval+` (124) 与 `MMLU-Pro` (160) 已完成落盘（零重复跑）；本次仅补齐其余 3 域：**`MBPP+` (338)、`AQuA-RAT` (214)、`HotpotQA` (160)**，合并构成**工作一 & 工作二共享的全量 5 域 996 题 2026 顶会基线成绩**。
- **新建脚本**：
  - `experiment/run_exp66a_ofamas_3domains.py`（子实验 66A：`OFA-MAS` WWW'26 其余 3 域）
  - `experiment/run_exp66b_topodim_3domains.py`（子实验 66B：`TopoDIM` ACL'26 其余 3 域）

---

## 2. 数据集切分与公平对齐口径（100% 防泄题）

| 数据集 | 训练集（严格前 40 题） | Held-Out 测试集 | 公平评判标准 |
| :--- | :---: | :---: | :--- |
| **`MBPP+`** | 前 **40 题** | 后 **338 题** | Official `EvalPlus` **Strict Plus Pass@1** (+ Base Pass@1)，双方均启用同口径 `assert` 公开样例解析修复 |
| **`AQuA-RAT`** | 前 **40 题** | 后 **214 题** | Official 5 选 1 Exact Choice Accuracy + 精确 Token |
| **`HotpotQA`** | 前 **40 题** | 后 **160 题** | Official Exact Match (EM) & Token F1，双方均对齐同修复口径原生 `HotpotQAPromptSet`（与 `ARG-Designer` `61.25% / 75.19%` 完全一致） |

---

## 3. 模型与 API 配置
- **主力 LLM**：`qwen-flash`
- **API 端点（`BASE_URL`）**：`https://ws-bjx663zx7bwrmebc.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`（仅从 `.env` 读取）
- **统一受控参数**：`temperature = 1.0`、`enable_thinking = false`、`max_tokens = 1000`、`seed = 42`
- **66A (`OFA-MAS` WWW'26)**：
  - 基于官方 `llm_generated_ofa_data.jsonl`（1,031 图）Stage 1/2 预训练，Stage 3 纳入全部 5 域前 40 题冷启动成功图（含 `MBPP+` 110、`AQuA` 109、`HotpotQA` 94，扩展角色词表兼容 `Lawyer`/`Economist`/`Programmer`，纯 CPU 0 API）；
  - Held-Out 统一走 `TestGraph`（`num_rounds=2`）评测 3 域 712 题；
  - 预估约 **`4,550` 次** `qwen-flash` API，耗时约 **18–20 分钟**。
- **66B (`TopoDIM` ACL'26)**：
  - 保留原生 5 节点异构 R-GCN 策略网络 + 温度退火（`2.0 → 0.5`）+ 多样性正则，逐域在前 40 题训练（`10×4`），冻结后评测 Held-Out；
  - 沿用 `TopoDIM` 官方默认轮数：`MBPP+` `num_rounds=2`、`AQuA-RAT` & `HotpotQA` `num_rounds=1`，并对齐 `MBPP+ assert` 解析与 `HotpotQAPromptSet`；
  - 预估约 **`9,900` 次** `qwen-flash` API，耗时约 **50–55 分钟**（每 25 题断点续跑）。

---

## 4. 产物保存路径（不入 Git 库）
- `results/exp65_2026_baselines_pilot/ofamas/{mbpp_plus,aqua,hotpotqa}/` 及合并 `summary_5domains.json`
- `results/exp65_2026_baselines_pilot/topodim/{mbpp_plus,aqua,hotpotqa}/` 及合并 `summary_5domains.json`
- **实验报告（完成后入库）**：`docs/experiments/EXP_66_2026_BASELINES_FULL_5DOMAINS_REPORT.md`
