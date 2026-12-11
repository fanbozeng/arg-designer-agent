# EXP-29 实验方案：在当前仓库复现 `SC@5 (CoT×5 纯投票)` 基线（对齐 `GDesigner` 仓库口径）

> **来源核查**：工作一 `GDesigner` 仓库里的 `SC@5`（`HotpotQA EM = 59.38%`）由 [run_strict_vanilla_cot.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/experiments/run_strict_vanilla_cot.py) 跑出。  
> **核心机制**：对同一道题用标准 Zero-Shot CoT prompt 在 `T = 1.0` 下独立采样 **5 次**，直接对提取出的 5 个最终答案做**纯多数投票（Majority Vote，无第 6 个裁判模型）**，每题固定 5 次 API 调用。

---

## 1. 实验配置（100% 复刻工作一 `SC@5` 严格设置）

| 配置项 | 参数值 |
| :--- | :--- |
| **评测模型** | `qwen-flash`（`ENABLE_THINKING=false`, `LLM_TEMPERATURE=1.0`, `LLM_MAX_TOKENS=1000`） |
| **采样方式** | `SC@5`（`K = 5` 次独立 Zero-Shot CoT 采样 + 纯多数投票，无额外综合/裁判调用） |
| **评测数据** | 与工作一/工作二完全相同的 `HotpotQA` 160 题 Held-Out 测试集（`hotpotqa_200.jsonl[40:]`） |
| **评测指标** | 同时报告 **EM** 与 **F1**（与当前仓库 `EXP-18 / EXP-28` 100% 同一把尺子对比） |
| **工程保障** | 每 20 题实时打印进度、独立落盘 `results/exp29_sc5_baseline/`，绝不覆盖任何历史数据 |

---

## 2. 预计 API 调用与费用预算（需用户确认后开跑）

* **先跑 `HotpotQA`（160 题 × 5 次采样）**：固定 **800 次 `qwen-flash` API 调用**，预计 **约 ¥0.25 元**（约 3–5 分钟）。
* *(如需扩展到全部 5 域 996 题，则固定 `996 × 5 = 4,980` 次 API，约 **¥1.60 元**。)*
