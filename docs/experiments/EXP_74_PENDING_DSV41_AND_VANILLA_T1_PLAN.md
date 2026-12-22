# EXP-74（待执行）：工作二 `DeepSeek-V4.1-Flash` 跨强底座验证与严格盲测 `Vanilla (T=1.0)` 补跑对齐文档

> **当前状态：挂起待跑（等待百炼 API 额度恢复）**
>
> 2026-12-22 预检时，本地 `.env` 与 `../GDesigner/.env` 均返回 `400 - Access denied, please make sure your account is in good standing`。待额度恢复后，通知即可按本文档直接执行，无需重新设计。

---

## 1. 分支与代码版本

- **当前 Git 分支**：`exp/dag-dpo-v2-pref-aug`
- **基线提交**：`5331ec9`（工作二 `OrthoDAG` 中文论文 v2 定稿）
- **相关已完成对齐实验（镜像参考）**：
  - 工作一 `SparoDAG` vs. `G-Designer` 在 **`HumanEval+`（124 题）+ `qwen-plus`** 已跑完并写入工作一文稿（`SparoDAG 91.94% / 0.69M` vs. `G-Designer 87.90% / 1.41M`）；
  - 工作二 `OrthoDAG` vs. `ARG-Designer` 在 **`HumanEval+`（124 题）+ `qwen-plus`** 已完成（`OrthoDAG 90.32%` vs. `ARG-Designer 83.87%`）。

---

## 2. 参考文献温度（Temperature）核查记录

直接核查本地 `/Users/caobenhui/Documents/02学校/大论文相关事项/论文/` 原文 PDF：

| 论文 | 原文温度设置 | 说明 |
| :--- | :--- | :--- |
| **`G-Designer` (ICML'25)** | p.6：单模型执行 **`temperature = 0`** | 与当前主表 `Vanilla (T=0)` 完全一致 |
| **`AgentPrune` (ICLR'25)** | p.8：多智能体生成 **`temperature = 1`** | 与当前主表多智能体 `T=1.0` 一致 |
| **`AgentDropout` (ACL'25)** | p.5：采样/多轮生成 **`temperature = 1`** | 与当前主表 `SC@5` / 多智能体一致 |
| **`ARG-Designer` / `GTD` / `TopoDIM`** | 正文未单独写明 LLM 采样温度 | 沿用上游框架默认设置 |

---

## 3. 待执行子实验清单

### 3.1 EXP-74A：工作二 `MBPP+`（338 题）`deepseek-v4.1-flash-1017` 跨强底座验证（零重训）

- **目的**：与工作一已在 `MBPP+`（338 题）上完成的 `DeepSeek-V4.1-Flash` 评测形成**完全镜像对齐**（双工作在 `HumanEval+` 均有 `qwen-plus`，在 `MBPP+` 均有 `DeepSeek-V4.1-Flash`）。
- **数据集与切分**：`MBPP+` 后部 **338 道 Held-Out 测试题**，官方 `EvalPlus` Strict Plus Pass@1（兼报 Base Pass@1）。
- **冻结权重（零重训）**：
  - 实验组 `OrthoDAG`：`results/exp36_code_plus_aligned/mbpp_plus/exp36_model.pth`（`no_repeat_roles = True`）
  - 对照组 `ARG-Designer`：`results/5domain_baseline/argdesigner_work_mbpp_plus_seed42/model/best_model.pth`（`no_repeat_roles = False`）
- **模型与 API 配置**：
  - `llm_name = "deepseek-v4.1-flash-1017"`（与工作一 `GDesigner/logs/dsv41/mbpp_ours_dsv41_seed42.log` 精确一致）
  - `BASE_URL` / `API_KEY`：从本地 `.env` 读取（严禁入库）
  - `temperature = 1.0`, `max_tokens = 1000`, `ENABLE_THINKING = false`, `seed = 42`, `num_rounds (K) = 2`
  - 开启 `--resume` 断点续跑与独立全局 Token 计数器。
- **预估开销与耗时**：约 `676` 题次 ≈ **`1.5M–1.8M` Token**，预计 **20–30 分钟**。
- **本地产物路径（不入库）**：`results/exp74a_mbpp_dsv41/`（`ours/`、`official/`、`summary.json`）。

### 3.2 EXP-74B：全 5 域（996 题）严格盲测口径 `Vanilla (T=1.0)` 补跑

- **目的**：补一组**与多智能体主表同温度（`T=1.0`）且与 `Vanilla (T=0)` / `SC@5` 同严格盲测口径**的单模型参考数据（零专家角色提示、零 `entry_point` 函数名泄露），彻底排除旧 `single_*_seed42` 因提示词混用造成的口径差异。
- **数据集与切分**：`HumanEval+` (124)、`MBPP+` (338)、`AQuA-RAT` (214)、`MMLU-Pro` (160)、`HotpotQA` (160)，总计 **996 道 Held-Out 测试题**。
- **模型与 API 配置**：
  - `llm_name = "qwen-flash"`
  - `temperature = 1.0`, `max_tokens = 1000`, `ENABLE_THINKING = false`, `seed = 42`
  - 提示词：100% 复用 `GDesigner/result/recheck/strict_*_vanilla_t0.log` 同款严格盲测单模型 Prompt（无角色、无 `entry_point` 泄露）。
- **预估开销与耗时**：共 `996` 次 API 调用 ≈ **`0.15M` Token**（极省），预计 **5–8 分钟**。
- **本地产物路径（不入库）**：`results/exp74b_strict_vanilla_t1/`（5 域 `per_task.json`、`summary.json`）。

---

## 4. 恢复额度后的执行步骤

1. 先跑 1-token 预检确认 `qwen-flash` 与 `deepseek-v4.1-flash-1017` 返回 `OK`；
2. 优先并发或顺序启动 **EXP-74B**（约 5 分钟）与 **EXP-74A**（约 25 分钟，带 `--resume`）；
3. 完成后统一运行官方 `evalplus.evaluate`，将结果汇总回 `docs/experiments/EXP_74_REPORT.md`，并按需同步至工作二 [paper_draft_zh_v2.md](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/reports/paper_draft_zh_v2.md) 表 2 / 表 5。
