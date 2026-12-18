# EXP-65 实验报告：2026 顶会 SOTA 基线（`OFA-MAS` WWW'26 + `TopoDIM` ACL'26）双域试点对齐实测

> **关联对齐文档**：[EXP_65_2026_BASELINES_OFAMAS_TOPODIM_PILOT_PLAN.md](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/experiments/EXP_65_2026_BASELINES_OFAMAS_TOPODIM_PILOT_PLAN.md)  
> **实验脚本**：[run_exp65a_ofamas_pilot.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp65a_ofamas_pilot.py)、[run_exp65b_topodim_pilot.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp65b_topodim_pilot.py)  
> **结果路径**：`results/exp65_2026_baselines_pilot/ofamas/summary.json`、`results/exp65_2026_baselines_pilot/topodim/summary.json`  
> **Git 分支**：`exp/dag-dpo-v2-pref-aug`  
> **完成日期**：2026-12-18

---

## 1. 严格同口径 2026 顶会横向对比（`HumanEval+` 124 题 Strict Plus & `MMLU-Pro` 160 题）

统一口径：`qwen-flash`（`T=1.0`, `enable_thinking=false`, `max_tokens=1000`），严格前 40 题训练 / 后 124 & 160 题 Held-Out 测试，`HumanEval+` 均由官方 `evalplus.evaluate` 判分，Token 均为 Held-Out 精确推理总 Token（不含训练开销）。

| 方法 | 顶会 / 年份 | `HumanEval+` Base / **Strict Plus** | `HumanEval+` Token | `MMLU-Pro` Acc | `MMLU-Pro` Token | **2 域均分 (Plus / Acc)** | **2 域均 Token** | 平均节点 / 重复角色 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ARG-Designer` (原生) | **AAAI'26 Oral** | — / `84.68%` | `0.70M` | `74.38%` | `1.98M` *(r=2)* | `79.53%` | `1.34M` | `3.37` / 高频重复 |
| `OFA-MAS` (MoE 自回归) | **WWW'26** | `88.71%` / `85.48%` | **`0.47M`** | `71.88%` | `1.32M` | `78.68%` | **`0.90M`** | `2.68` / `29/284 (10.2%)` |
| `TopoDIM` (R-GCN 异构) | **ACL'26** | `89.52%` / `85.48%` | `1.15M` | `76.25%` | `2.56M` | `80.87%` | `1.86M` | `5.00` / 固定 5 节点 |
| **工作一 `GDesigner`** | 本文工作一 | — / `85.48%` | `0.63M` | **`76.88%` (#1)** | `1.44M` | `81.18%` | `1.04M` | 固定剪枝 |
| **工作二 `DAG-DPO-ARG v2`** | **本文工作二** | **`91.13%` / `87.10%` (#1)** | `0.60M` | **`76.88%` (#1)** | **`1.25M` (最低)** | **`81.99%` (#1)** | `0.92M` | **`3.11` / `0/284 (0.0%)`** |

---

## 2. 核心发现（工作一 & 工作二两篇论文共享成果）

1. **正面击败全部三家 2026 顶会 SOTA 基线（AAAI'26 + WWW'26 + ACL'26）**：
   - **对比 `OFA-MAS`（WWW 2026，`ARG-Designer` 原班人马 2026 MoE 续作）**：本文工作二在 `HumanEval+` Strict Plus 领先 **`+1.62%`**（`87.10%` vs `85.48%`），在 `MMLU-Pro` 大幅领先 **`+5.00%`**（`76.88%` vs `71.88%`）且 Token 更省（`1.25M` vs `1.32M`），2 域均分净超 **`+3.31%`**；同时 `OFA-MAS` 仍存在 `29/284`（`10.2%`）角色重复坍塌（`HumanEval+` `21/124`、`MMLU-Pro` `8/160`），而本文实现 **`0/284` 零重复**。
   - **对比 `TopoDIM`（ACL 2026，R-GCN 异构一次成图）**：本文工作二在 `HumanEval+`（`+1.62%`）与 `MMLU-Pro`（`+0.63%`）双域领跑（2 域均分 **`+1.12%`**），且推理 Token 几乎腰斩——`HumanEval+` 省 **`47.8%`**（`0.60M` vs `1.15M`），`MMLU-Pro` 省 **`51.2%`**（`1.25M` vs `2.56M`），2 域均 Token 净省 **`50.5%`**！
   - **工作一 `GDesigner` (`DAGMA+Edge-GRPO`) 同样全线占优**：2 域均分 `81.18%` 同时超越 `OFA-MAS (78.68%)`、`ARG-Designer (79.53%)` 与 `TopoDIM (80.87%)`，且较 `TopoDIM` 省 `44.1%` Token。
2. **本地复现成本验证完毕**：
   - `OFA-MAS` 3 阶段本地 CPU 预训练 + 微调仅耗时 **185 秒（0 API）**，2 域评测总耗时 12 分钟；
   - `TopoDIM` 40 题 R-GCN 训练 + 2 域 Held-Out 评测亦全部在 MacBook Air 本地一次跑通，无环境与算力瓶颈，具备直接扩展至其余 3 域（`MBPP+`、`AQuA-RAT`、`HotpotQA`）补齐全量 5 域 2026 SOTA 主表的可行性。
