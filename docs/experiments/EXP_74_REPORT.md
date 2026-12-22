# EXP-74 实验报告：工作二 `DeepSeek-V4.1-Flash` 跨强底座验证与全 5 域严格盲测 `Vanilla (T=1.0)`

- **执行日期**：2026-12-22
- **Git 分支**：`exp/dag-dpo-v2-pref-aug`
- **API 配置**：`BASE_URL = https://dashscope.aliyuncs.com/compatible-mode/v1`，`max_tokens = 1000`，`ENABLE_THINKING = false`，`seed = 42`

---

## 1. EXP-74A：`MBPP+`（338 Held-Out）`deepseek-v4.1-flash-1017` 跨强底座对照（零重训）

- **脚本**：`experiment/run_exp74a_mbpp_dsv41.py`（$K=2$ 轮，官方 `evalplus.evaluate`）
- **产物**：`results/exp74a_mbpp_dsv41/summary.json`、`logs/exp74/exp74a_mbpp_dsv41.log`

| 方法 | Base Pass@1 | **Plus Pass@1** | Strict `base&&plus` | 平均节点 | 重复角色题数 | Eval 总 Token | API 调用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原生 `ARG-Designer` (AAAI'26) | `91.12%` (308/338) | `76.33%` (258/338) | `76.33%` (258/338) | `3.50` | `235 / 338` (`69.5%`) | `1.23M` (`1,231,677`) | `1,905` |
| **本文 `OrthoDAG` (Ours)** | **`91.42%`** (309/338) | **`80.18%`** (271/338) | **`79.59%`** (269/338) | **`3.44`** | **`0 / 338` (`0.0%`)** | **`0.84M`** (`836,512`) | **`1,226`** |
| **相对增益 $\Delta$** | `+0.30%` | **`+3.85%` (+13 题)** | **`+3.26%` (+11 题)** | `-1.7%` | **彻底归零** | **`-32.1%`** | **`-35.6%`** |

---

## 2. EXP-74B：全 5 域（996 Held-Out）严格盲测 `Vanilla (T=1.0)` 补跑（`qwen-flash`）

- **脚本**：`../GDesigner/experiments/run_strict_vanilla_cot.py`（`--mode vanilla --temperature 1.0`）
- **产物**：`results/exp74b_strict_vanilla_t1/`、`logs/exp74/exp74b_vanilla_t1.log`

| 基准（Held-Out 题数） | `Vanilla (T=1.0)` 严格盲测 | Eval Token | API 调用 |
| :--- | :---: | :---: | :---: |
| `HumanEval+` (124) | Plus **`84.68%`** (`105/124`, Base `90.32%`) | `0.08M` (`84,057`) | `124` |
| `MBPP+` (338) | Plus **`71.01%`** (`240/338`, Base `86.39%`) | `0.16M` (`164,194`) | `338` |
| `AQuA-RAT` (214) | Acc **`78.04%`** (`167/214`) | `0.13M` (`125,210`) | `214` |
| `MMLU-Pro` (160) | Acc **`66.25%`** (`106/160`) | `0.10M` (`103,862`) | `160` |
| `HotpotQA` (160) | EM **`56.88%`** / F1 **`72.85%`** | `0.24M` (`241,472`) | `160` |
| **5 域宏平均** | **EM `71.37%` / F1 `74.56%`** | **`0.14M`**（总 `718,795`） | `996` |

## 3. 结论与文稿同步

- `EXP-74A` 与 `EXP-74B` 均已写入 `docs/reports/paper_draft_zh_v2.md`（表 2、表 5、摘要、第 4.2/4.4 节与第 6.1 节）。
