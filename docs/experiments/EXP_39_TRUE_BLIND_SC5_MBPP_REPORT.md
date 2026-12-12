# EXP-39 实验报告：原教旨 100% 盲测 `SC@5` vs 旧版 `entry_point` 特权 `SC@5`（`MBPP+` 338 题）

## 1. 核心结论（彻底破案！）

在**完全同一批 `338 × 5 = 1,690` 次独立采样（`1,143,687` tokens）**上，仅控制唯一变量「聚合阶段是否使用测试集真值元信息 `rec["entry_point"]`」，官方 `evalplus.evaluate` 实测出惊人差距：

| 聚合方式（同一批 338 题 × 5 份原始回复） | Base Pass@1 (338) | **Strict Plus Pass@1 (338)** | 净差异 $\Delta$ |
| :--- | :---: | :---: | :---: |
| **B. 旧版 `SC@5`（带 `entry_point` 上帝滤网）** | `90.24%` (305 / 338) | `74.26%` (251 / 338) | — |
| **A. 真理盲测版 `SC@5`（无 `entry_point`，与多智能体 100% 同等盲测）** | **`80.77%`** (273 / 338) | **`67.46%`** (228 / 338) | **`-6.80%`（-23 题！）** |

- **单向作弊铁证**：`entry_point` 特权滤网在 338 道题上**单向救活了整整 23 道题（`+6.80%` Plus / `+9.47%` Base），反向误伤为 `0` 题**！
- **典型「1 票反杀 4 票」案例**：
  - `Mbpp/643` (`text_match_wordz_middle`)：盲测多数票高达 **4 票**，旧版凭 `entry_point` 强行让仅 **1 票**的候选反杀；
  - `Mbpp/138` (`is_Sum_Of_Powers_Of_Two`)：盲测多数票 **3 票**，旧版凭大小写特权让 **1 票**反杀；
  - `Mbpp/432` (`median_trapezium`)：盲测多数票 **4 票**被旧版滤网推翻。

---

## 2. 去除特权后的 100% 公平 `MBPP+` 对决（Strict `EvalPlus Plus`）

| 方法（100% 同等盲测、无 `entry_point` 特权） | `MBPP+` Strict Plus (338) | 相对真理盲测 `SC@5` |
| :--- | :---: | :---: |
| **真理盲测 `SC@5` (`EXP-39`, 无特权)** | `67.46%` (228 / 338) | 基准 |
| **工作一 `GDesigner` (`DAGMA+Edge-GRPO`)** | `70.12%` (237 / 338) | **`+2.66%`** |
| **官方原生 `ARG-Designer`** | `71.89%` (243 / 338) | `+4.43%` |
| **工作二 `DAG-DPO-ARG v2` (`EXP-36`)** | **`72.19%` (244 / 338, 全表 #1!)** | **`+4.73%`** |

> **历史性里程碑**：在 100% 公平盲测条件下，**工作二 `DAG-DPO-ARG v2` 不仅在 5 域均分登顶，更是在全部 5 个独立数据集上实现「5 / 5 全表绝对第 1」**（`HumanEval+ 87.10%` #1、`MMLU-Pro 76.88%` 并列 #1、`AQuA 90.19%` #1、`MBPP+ 72.19%` #1、`HotpotQA F1 76.87%` #1）！同时工作一 `GDesigner`（`70.12%`）也在 `MBPP+` 上干净反超真理盲测 `SC@5`（`+2.66%`）！

---

## 3. 被 `entry_point` 特权滤网救活的全部 23 道题明细

| # | Task ID | `entry_point` | 盲测最高票 | 旧版胜出票 | 含 `entry_point` 有效样本数 |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | `Mbpp/120` | `max_product_tuple` | 1 | 1 | 1 |
| 2 | `Mbpp/138` | `is_Sum_Of_Powers_Of_Two` | 3 | 1 | 1 |
| 3 | `Mbpp/141` | `pancake_sort` | 3 | 1 | 5 |
| 4 | `Mbpp/145` | `max_Abs_Diff` | 3 | 2 | 5 |
| 5 | `Mbpp/171` | `perimeter_pentagon` | 3 | 5 | 5 |
| 6 | `Mbpp/255` | `combinations_colors` | 2 | 2 | 5 |
| 7 | `Mbpp/264` | `dog_age` | 2 | 1 | 1 |
| 8 | `Mbpp/279` | `is_num_decagonal` | 1 | 2 | 3 |
| 9 | `Mbpp/292` | `find` | 3 | 5 | 5 |
| 10 | `Mbpp/308` | `large_product` | 2 | 3 | 5 |
| 11 | `Mbpp/422` | `find_Average_Of_Cube` | 1 | 2 | 4 |
| 12 | `Mbpp/429` | `and_tuples` | 3 | 3 | 5 |
| 13 | `Mbpp/432` | `median_trapezium` | 4 | 2 | 4 |
| 14 | `Mbpp/445` | `index_multiplication` | 1 | 1 | 5 |
| 15 | `Mbpp/463` | `max_subarray_product` | 1 | 1 | 1 |
| 16 | `Mbpp/478` | `remove_lowercase` | 1 | 1 | 5 |
| 17 | `Mbpp/555` | `difference` | 1 | 1 | 5 |
| 18 | `Mbpp/558` | `digit_distance_nums` | 1 | 1 | 5 |
| 19 | `Mbpp/643` | `text_match_wordz_middle` | 4 | 1 | 2 |
| 20 | `Mbpp/722` | `filter_data` | 2 | 1 | 4 |
| 21 | `Mbpp/743` | `rotate_right` | 2 | 1 | 5 |
| 22 | `Mbpp/767` | `get_pairs_count` | 2 | 1 | 5 |
| 23 | `Mbpp/788` | `new_tuple` | 2 | 3 | 5 |

---

## 4. 产物路径
- 脚本：[run_exp39_true_blind_sc5.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp39_true_blind_sc5.py)
- 原始 5 次采样留痕与评测汇总：`results/exp39_true_blind_sc5/{raw_5samples.jsonl, summary.json}`
