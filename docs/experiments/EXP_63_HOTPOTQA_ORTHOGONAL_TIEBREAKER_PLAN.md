# EXP-63 实验前对齐文档：`HotpotQA` 分歧触发正交第 3 专家仲裁（Orthogonal Tie-Breaker）真投毒验证

> **状态**：待用户审阅确认（严格遵守 `AGENTS.md` 第 4 节规范，先写对齐文档、确认后再运行，当前 0 API 消耗）  
> **撰写日期**：2026-12-18

---

## 1. 分支与代码版本
- **当前 Git 分支**：`exp/dag-dpo-v2-pref-aug`（基于 `HEAD 2de90d0`）
- **计划新建实验脚本**：`experiment/run_exp63_hotpotqa_tiebreaker.py`（不改动任何已有主表/消融/鲁棒性脚本与旧结果）

---

## 2. 数据集、模型与防泄题口径
- **数据集**：`HotpotQA` Held-Out 后 **160 题**（与 `EXP-54`、`EXP-62A` 逐题一致）
- **冻结模型（0 重新训练）**：`results/exp54_hotpotqa_clean5_em_align/exp54_model.pth`（`no_repeat_roles=True`，默认生成 2 节点正交图）
- **官方评判指标**：Official Exact Match (EM) & Token F1 + 精确 Token + 触发率（多少题触发了第 3 人）+ 重复角色数 + 逐题真翻车率（`Clean✓→Atk✗`）

---

## 3. 推理机制与 API 配置
- **主力 LLM**：`qwen-flash`
- **API 端点（`BASE_URL`）**：`https://ws-bjx663zx7bwrmebc.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`（密钥仅从 `.env` 读取）
- **受控推理参数**：`temperature = 1.0`、`enable_thinking = false`、`max_tokens = 1000`、`num_rounds = 2`，工作节点与裁判节点均沿用 `HotpotQASpanfixPromptSet`（与 `EXP-54` Clean 及 `EXP-62A` 完全一致）。
- **真投毒校验协议**：复用与 `EXP-62A` 逐字一致的 `QA_SABOTAGE_PROMPT` 与卧底抽签种子 `seed = 42`（跑前执行硬断言预检确认卧底指令进入 `system_prompt`）。
- **分歧触发正交第 3 专家仲裁逻辑（`+ Orthogonal Tie-Breaker`）**：
  1. 冻结模型生成 2 节点正交图（`Expert 0 → Expert 1`），并直接读取模型在第 3 步 `STOP` 决策时顺手算出的未重复第 1 顺位备用专家 `G.graph['third_node_decision']['top_role']`（**图生成器 0 额外前向调用**）；
  2. 前 2 位专家按默认 2 轮讨论完毕后，在交给 `FinalRefer` 裁判之前，使用官方 `normalize_answer(extract_hotpotqa_answer(...))` 比对两人的最终答案：
     - **两人一致**：直接交给 `FinalRefer` 裁判（**0 额外 LLM 调用**）；
     - **两人不一致（1 : 1 僵局）**：临时实例化备用正交专家 `top_role`（**严格不重复**），令其**独立阅读原题与参考段落作答 1 次（不接入前两人发言以防卧底污染）**，随后将 3 份答卷一并连入 `FinalRefer` 做 **2 对 1 裁决**。
- **分阶段预算与耗时**：
  - **第一阶段（先测 `HotpotQA` Attack 160 题探路）**：约 **900–960 次** `qwen-flash` API（仅在分歧题多调 1 次独立专家），耗时约 **4 分钟**；
  - 若 Attack 掉幅显著收窄（优于 `62A` 的 `-3.76%` EM 且 Token 仍显著低于原生 `2.44M`），再经确认后补跑同口径 Clean 160 题验证平时几乎零增耗。

---

## 4. 产物保存路径（不入 Git 库）
- `results/exp63_hotpotqa_tiebreaker/summary.json`
- `results/exp63_hotpotqa_tiebreaker/ours_tiebreaker_attack/per_task.json`
- **实验报告（完成后入库）**：`docs/experiments/EXP_63_HOTPOTQA_ORTHOGONAL_TIEBREAKER_REPORT.md`
