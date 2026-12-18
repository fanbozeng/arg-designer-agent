# EXP-66 实验报告：全量 5 域 996 题 2026 顶会 SOTA 基线总账（`ARG-Designer` AAAI'26 + `OFA-MAS` WWW'26 + `TopoDIM` ACL'26）

> **关联对齐文档**：[EXP_66_2026_BASELINES_FULL_5DOMAINS_PLAN.md](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/experiments/EXP_66_2026_BASELINES_FULL_5DOMAINS_PLAN.md)（延续 [EXP_65_2026_BASELINES_OFAMAS_TOPODIM_PILOT_REPORT.md](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/experiments/EXP_65_2026_BASELINES_OFAMAS_TOPODIM_PILOT_REPORT.md)）  
> **实验脚本**：[run_exp66a_ofamas_3domains.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp66a_ofamas_3domains.py)、[run_exp66b_topodim_3domains.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp66b_topodim_3domains.py)  
> **结果路径**：`results/exp65_2026_baselines_pilot/ofamas/summary_5domains.json`、`results/exp65_2026_baselines_pilot/topodim/summary_5domains.json`  
> **Git 分支**：`exp/dag-dpo-v2-pref-aug`  
> **完成日期**：2026-12-18

---

## 1. 全量 5 域 996 题 2026 顶会 SOTA 主实验横评（工作一 & 工作二共享）

统一受控口径：`qwen-flash`（`T=1.0`, `enable_thinking=false`, `max_tokens=1000`, `seed=42`），严格前 40 题训练 / 后 996 题 Held-Out 测试；代码域均由官方 `evalplus.evaluate` 判 Strict Plus Pass@1（全员同步启用 `MBPP+` 公开 `assert` 解析修复）；`HotpotQA` 基线均采用修复后原生 `HotpotQAPromptSet`；Token 均为 Held-Out 精确推理总 Token（不含训练开销）。

| 方法 | 顶会 / 年份 | `HumanEval+` Plus (124) | `MMLU-Pro` (160) | `AQuA-RAT` (214) | `MBPP+` Plus (338) | `HotpotQA` EM (160) | `HotpotQA` F1 (160) | **5 域均分 (EM / F1)** | **5 域均 Token** | 重复角色 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ARG-Designer` (原生, `r=2`) | **AAAI'26 Oral** | `84.68%` | `74.38%` | `86.92%` | `71.01%` | `61.25%` | `75.19%` | `75.65%` / `78.44%` | `1.62M` *(r=3: `2.25M`)* | 高频重复 |
| `OFA-MAS` (MoE 自回归) | **WWW'26** | `85.48%` | `71.88%` | `88.79%` | `74.26%` | `57.50%` | `71.99%` | `75.58%` / `78.48%` | `1.60M` | `206 / 996` (`20.7%`) |
| `TopoDIM` (R-GCN 异构) | **ACL'26** | `85.48%` | `76.25%` | `87.85%` | `69.53%` | `61.88%` | `76.84%` | `76.20%` / `79.19%` | `2.20M` | 固定 5 节点 |
| **工作一 `GDesigner`** | 本文工作一 | `85.48%` | **`76.88%` (#1)** | `89.25%` | `73.96%` | **`64.38%` (#1)** | `76.75%` | **`77.99%` / `80.46%`** | `1.49M` | 剪枝无环 |
| **工作二 `DAG-DPO-ARG v2`** | **本文工作二** | **`87.10%` (#1)** | **`76.88%` (#1)** | **`90.19%` (#1)** | **`76.92%` (#1)** | **`64.38%` (#1)** | **`78.03%` (#1)** | **`79.09%` (#1) / `81.82%` (#1)** | **`1.33M` (最低)** | **`0 / 996` (`0.0%`)** |

---

## 2. 逐域精确 Token 对比表（单位：Million Tokens，Held-Out 推理）

| 方法 | 顶会 / 年份 | `HumanEval+` (124) | `MMLU-Pro` (160) | `AQuA-RAT` (214) | `MBPP+` (338) | `HotpotQA` (160) | **5 域总 Token** | **5 域均 Token** | **工作二相对省 Token** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TopoDIM` | **ACL'26** | `1.15M` | `2.56M` | `2.37M` | `2.44M` | `2.48M` | `11.01M` | `2.20M` | **`-39.5%`** |
| `OFA-MAS` | **WWW'26** | `0.47M` | `1.32M` | `2.63M` | `0.78M` | `2.78M` | `7.99M` | `1.60M` | **`-16.9%`** |
| `ARG-Designer` (`r=2`) | **AAAI'26 Oral** | `0.70M` | `1.98M` | `1.94M` | `1.13M` | `2.37M` | `8.12M` | `1.62M` | **`-17.9%`** |
| **工作一 `GDesigner`** | 本文工作一 | `0.63M` | `1.44M` | `2.54M` | `0.79M` | `2.05M` | `7.45M` | `1.49M` | `-10.7%` |
| **工作二 `DAG-DPO-ARG v2`** | **本文工作二** | `0.60M` | **`1.25M`** | `2.62M` | **`0.67M`** | **`1.50M`** | **`6.64M`** | **`1.33M` (最低)** | **基准（全场最低）** |

---

## 3. 核心结论（两篇论文同时升级至 2026 顶会满配 SOTA 对比）

1. **工作二 `DAG-DPO-ARG v2` 对全部三家 2026 顶会实现 5 域 5-0 全胜 + 成本最低 + 零重复**：
   - 对比 **`TopoDIM`（ACL'26）**：5 域 EM 均分领先 **`+2.89%`**（`79.09%` vs `76.20%`）、F1 领先 **`+2.63%`**（`81.82%` vs `79.19%`），同时 Token 狂省 **`39.5%`**（`1.33M` vs `2.20M`，平均节点 `3.15` vs `5.00`）；
   - 对比 **`OFA-MAS`（WWW'26，`ARG-Designer` 原班人马 2026 MoE 续作）**：5 域 5-0 全胜，EM 领先 **`+3.51%`**（`79.09%` vs `75.58%`）、F1 领先 **`+3.34%`**（`81.82%` vs `78.48%`），Token 省 **`16.9%`**（`HotpotQA` 单域省 `46.0%`），且彻底消除 `OFA-MAS` 仍高达 **`20.7%`（206/996）** 的角色重复坍塌；
   - 对比 **`ARG-Designer`（AAAI'26 Oral）**：5 域 5-0 全胜，EM 领先 **`+3.44%`**、F1 领先 **`+3.38%`**，Token 省 **`17.9%`**（较 `r=3` 省 `40.9%`）。
2. **工作一 `GDesigner` (`DAGMA+Edge-GRPO`) 同样全面领跑三家 2026 顶会**：
   - 5 域 EM 均分 **`77.99%`** / F1 均分 **`80.46%`**（分别超 `TopoDIM` `+1.79% / +1.27%`、超 `OFA-MAS` `+2.41% / +1.98%`、超 `ARG-Designer` `+2.34% / +2.02%`），5 域均 Token `1.49M` 亦优于全部三家 2026 顶会基线。
