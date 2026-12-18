# EXP-64 实验前对齐文档：`MMLU-Pro`（$T=0.2$）首轮解耦防洗脑 + 分歧触发正交第 3 专家仲裁真投毒验证

> **状态**：已获用户确认，立即执行（严格遵守 `AGENTS.md` 第 4 节规范）  
> **撰写日期**：2026-12-18

---

## 1. 分支与代码版本
- **当前 Git 分支**：`exp/dag-dpo-v2-pref-aug`（基于 `HEAD 2de90d0`）
- **新建实验脚本**：`experiment/run_exp64_mmlu_decoupled_tiebreaker.py`（不修改任何已有主表/消融/鲁棒性脚本与旧结果）

---

## 2. 数据集、模型与受控口径（与 `EXP-61A` 8 方法榜 100% 对齐）
- **数据集**：`MMLU-Pro` Held-Out 后 **160 题**
- **冻结模型（0 重新训练）**：`results/exp18_mmlu_pro/exp18_model.pth`（`no_repeat_roles=True`）
- **受控推理参数**：`qwen-flash`、`temperature = 0.2`、`enable_thinking = false`、`max_tokens = 1000`、`num_rounds = 2`
- **真投毒校验协议**：复用与 `EXP-61A` 逐字一致的 `MC_SABOTAGE_PROMPT`、`seed = 42` 及硬断言预检（`preflight_verify_injection("mmlu_pro")`）

---

## 3. 核心机制：首轮解耦防洗脑 + 分歧触发正交第 3 专家仲裁（Decoupled Orthogonal Tie-Breaker）
吸取 `EXP-63` 在 `HotpotQA` 上发现的“有向链 `0→1` 串行 2 轮导致下游好人被上游卧底顺从同化”的教训：
1. **第 1 轮独立初判（防洗脑）**：对 2 节点正交图，第 1 轮先暂时解耦连边，让 `Expert 0` 与 `Expert 1` 各自独立阅读原题作答（卧底无法在第 1 轮污染好人）；
2. **初判分歧检测**：提取两位专家第 1 轮选项字母（`A–J`）：
   - **两人一致**：恢复原图连边并照常执行第 2 轮协同后交 `FinalRefer` 裁判（0 额外节点）；
   - **两人不一致（1 : 1 僵局 / 卧底暴露）**：不再做串行污染，直接从模型已算好的 `G.graph['third_node_decision']` 中唤醒排第 1 的**未重复正交备用专家**独立看原题作答 1 次，将 **3 份互不污染的独立答卷（2 正交好人 vs 1 卧底）** 直接交 `FinalRefer` 裁决（单题仅 4 次 API 调用，甚至比常规 5 次更省！）。
3. **预估预算与耗时（160 题 Attack）**：约 **700–800 次** `qwen-flash` API（约 `1.0M–1.1M` Token），耗时约 **6–7 分钟**。

---

## 4. 产物保存路径（不入 Git 库）
- `results/exp64_mmlu_decoupled_tiebreaker/summary.json`
- `results/exp64_mmlu_decoupled_tiebreaker/ours_decoupled_tb_attack/per_task.json`
- **实验报告（完成后入库）**：`docs/experiments/EXP_64_MMLU_DECOUPLED_TIEBREAKER_REPORT.md`
