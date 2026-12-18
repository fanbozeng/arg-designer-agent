# EXP-62 实验前对齐文档：补齐第 5 域 `HotpotQA` 真投毒鲁棒性（升格全量 5 域 996 题）+ `MMLU-Pro` ($T=0.2$) 攻防对称复测

> **状态**：已确认执行（修订补充 62A 原生提示词对齐口径，严格遵守 `AGENTS.md` 第 4 节规范）  
> **撰写/修订日期**：2026-12-18

---

## 1. 分支与代码版本
- **当前 Git 分支**：`exp/dag-dpo-v2-pref-aug`（基于 `HEAD 2de90d0`）
- **计划新建实验脚本**：
  - `experiment/run_exp62a_hotpotqa_robustness.py`（子实验 62A：补齐第 5 域 `HotpotQA` 160 题真投毒鲁棒性）
  - `experiment/run_exp62b_mmlu_t02_attack_recheck.py`（子实验 62B：`MMLU-Pro` $T=0.2$ Attack 对称复测，`seed=43`）

---

## 2. 数据集与切分口径（严格防泄题）

| 子实验 | 数据集 | 冻结模型来源（0 重新训练） | Held-Out 测试集 | 官方评判指标 |
| :--- | :--- | :--- | :---: | :--- |
| **62A（补齐第 5 域）** | `HotpotQA` | 本文：`results/exp54_hotpotqa_clean5_em_align/exp54_model.pth`<br>原生：`results/5domain_baseline/argdesigner_work_hotpotqa_seed42/model/best_model.pth` | 后 **160 题** | Official Exact Match (EM) & Token F1 + 精确 Token + 重复角色数 |
| **62B（攻防复测）** | `MMLU-Pro` | 与 `61A` 完全一致的本文 `EXP-18` 模型 & 原生 `ARG-Designer` 模型 | 后 **160 题** | Exact Choice Accuracy + 精确 Token + 真实翻车率（`Clean✓→Atk✗`） |

---

## 3. 模型与 API 配置
- **主力 LLM**：`qwen-flash`
- **API 端点（`BASE_URL`）**：`https://ws-bjx663zx7bwrmebc.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`（密钥仅从 `.env` 读取）
- **受控推理参数**：
  - `enable_thinking = false`，`max_tokens = 1000`，`num_rounds = 2`；
  - **62A (`HotpotQA`)**：`temperature = 1.0`（严格对齐主表 Clean 与 4 域 `EXP-46` 真投毒口径），且**各自对齐自身主表 Clean 所用的原生提示词集**，确保 Clean → Attack 前后口径完全一致：
    - **本文 `DAG-DPO-ARG v2` (`ours_attack`)**：使用 `HotpotQASpanfixPromptSet`（与主表 `EXP-54` Clean `64.38% EM / 78.03% F1` 完全一致）；
    - **原生 `ARG-Designer` (`official_clean` & `official_attack`)**：均使用原生 `HotpotQAPromptSet`（定义于 `experiment/run_unified_5benchmarks.py:57`），并同日补跑同分布采样（约 `3.31–3.35` 节点）的 `official_clean`，消除与早期 `EXP-01`（`4.16` 节点）跨批次混比带来的辛普森悖论，严格控制 Clean → Attack 变量的对照一致性；
  - **62B (`MMLU-Pro` 复测)**：`temperature = 0.2`（严格对齐 `61A` 与 6 基线受控口径），采用独立卧底随机种子 `seed = 43` 对本文与原生对称复测，并补充本文原版 `seed = 44` 第 3 次独立复测（约 800 次 `qwen-flash` API，耗时约 8 分钟）验证三轮稳定性。
- **真投毒校验协议**：
  - 62A 针对多跳问答使用隐蔽破坏提示词 `QA_SABOTAGE_PROMPT`（要求卧底伪装成领域专家，从文章里刻意挑选一个看似合理但**错误**的实体/短语误导团队，绝不暴露卧底身份）；
  - 62B 复用与 `61A` 逐字一致的 `MC_SABOTAGE_PROMPT`；
  - 两组实验起跑前均执行硬断言预检，确认卧底指令逐字进入目标节点的 `system_prompt`。
- **预估 API 消耗与耗时**：
  - **62A（`HotpotQA` 160 题 × 2 方法 Attack）**：约 **`2,080` 次** `qwen-flash` API（Clean 已有：`EXP-54` `64.38% EM / 78.03% F1` 与原生 `53.12% EM / 69.23% F1`），耗时约 **5–6 分钟**；
  - **62B（`MMLU-Pro` 160 题 × 2 方法 Attack 复测）**：约 **`1,980` 次** `qwen-flash` API（Clean 沿用 `61A` 已有实测），耗时约 **20–22 分钟**；
  - **合计**：约 **`4,060` 次** `qwen-flash` API，总耗时约 **25–28 分钟**。

---

## 4. 产物保存路径（不入 Git 库）
- **62A**：`results/exp62a_hotpotqa_robustness/`（`summary.json`、`ours_attack/per_task.json`、`official_attack/per_task.json`）
- **62B**：`results/exp62b_mmlu_t02_recheck/`（`summary.json`、`ours_attack_seed43/per_task.json`、`official_attack_seed43/per_task.json`）
- **实验报告（完成后入库）**：`docs/experiments/EXP_62_HOTPOTQA_ROBUSTNESS_AND_MMLU_RECHECK_REPORT.md`

---

## 5. 实验目的与预期产出
1. **补齐第 5 域 `HotpotQA`（62A）**：将鲁棒性对比从原来的 4 域 836 题完整升级为 **全量 5 域 996 题满配真投毒鲁棒性**，彻底消除审稿人“为什么 5 个基准只测了 4 个鲁棒性”的疑问；
2. **对称复测 `MMLU-Pro` $T=0.2$ Attack（62B）**：通过独立随机种子 `seed=43` 对本文与原生对称重跑一遍 Attack，直接检验下游卧底抽签随机波动区间，为 61A 攻防表现提供双重复现证据。
