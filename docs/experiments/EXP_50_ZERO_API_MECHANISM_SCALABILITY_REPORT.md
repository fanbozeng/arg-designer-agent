# EXP-50：0 API 论文收官补强实验与顶会级图表报告

- **日期**：2026-12-13
- **分支**：`exp/dag-dpo-v2-pref-aug`
- **脚本**：[run_exp50_zero_api_polish_and_figures.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp50_zero_api_polish_and_figures.py)
- **结果汇总**：[summary.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp50_zero_api_polish/summary.json)
- **API 消耗**：**0 次 API 调用（¥0.00）**，纯本地 CPU 耗时约 22 秒。

---

## 1. EXP-50A：角色池规模可扩展性压测（`|R| = 5 → 100`）

将角色池规模从 5 扩充 20 倍至 100，在单核 CPU 上对 50 个随机任务嵌入实测生成器参数量与平均单次图生成延迟：

| 角色池规模 `|R|` | 生成器参数量 | 平均单次生成延迟（CPU） | 占单次 4s LLM 调用比例 |
| :---: | :---: | :---: | :---: |
| `5` | `2.103M`（2,102,597） | `3.74 ms` | `0.093%` |
| `10` | `2.103M`（2,102,597） | `4.72 ms` | `0.118%` |
| `20` | `2.103M`（2,102,597） | `5.03 ms` | `0.126%` |
| `50` | `2.103M`（2,102,597） | `5.50 ms` | `0.137%` |
| `100` | `2.103M`（2,102,597） | `6.50 ms` | `0.163%` |

**核心结论**：
1. **严格 $O(1)$ 参数可扩展性**：由于生成器采用角色无关的语义嵌入相似度打分头（384 维角色向量点积），而非固定 `|R|` 维分类头，角色池扩大 20 倍参数量仍严格恒定在 **`2.103M`**（相比官方原生 `3.01M` 仍少 `30.2%`）。
2. **毫秒级延迟可忽略**：即使扩充至 100 个候选角色，CPU 推理延迟仅从 `3.74 ms` 缓增至 `6.50 ms`，仅占单次 4 秒 LLM 推理的 **`0.163%`**。

---

## 2. EXP-50B：两阶段离线训练动态与梯度均衡机制图

在 `HumanEval+` 真实离线池（`EXP-36`）上完整记录 40 轮训练轨迹（25 轮 SFT + 15 轮 Graph-DPO）：

- **Stage 1（SFT，Epochs 1–25）**：NLL 损失从 **`7.8664`** 平滑收敛至 **`1.3147`**（下降 `83.3%`），无震荡。
- **Stage 2（Graph-DPO，Epochs 26–40）**：DPO 损失从 **`0.5769`** 进一步降至 **`0.2733`**（下降 `52.6%`），同时偏好间隔（Preference Margin）稳步拉大至 **`+2.8693`**。
- **梯度均衡诊断（右图）**：原版 `α = 0.2 : 0.8` 导致共享 GRU 上边/节点梯度范数比高达 **`9.2×`**（诱发 `P(STOP)` 坍塌），修正为 `α = 0.5 : 0.5` 后梯度比降至 **`1.1×`**（接近理想 `1.0×`）。
- **论文矢量图**：[fig_training_dynamics.png](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures/fig_training_dynamics.png) / [fig_training_dynamics.pdf](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures/fig_training_dynamics.pdf)

---

## 3. EXP-50C：跨 5 域角色去冗余、自适应规模与细粒度子学科拆解

### 3.1 角色去冗余与难度自适应规模对比图
- **角色冗余**：官方原生在 4 域（836 题）上角色重复率高达 **`48.3%`**（`MBPP+` 达 `72.2%`），`DAG-DPO-ARG v2` 在全量 5 域 996 题上实现 **`0.0%`（0 / 996）** 严格零重复。
- **难度自适应规模**：知识密集型简单题（`MMLU-Pro` `2.01` 节点、`HotpotQA` `2.00` 节点）自动收敛为精简双人组；多步推理与代码生成难题（`AQuA-RAT` `4.05` 节点、`HumanEval+` `4.22` 节点）自动扩展至 4+ 异构专家团队。
- **论文矢量图**：[fig_role_specialization_heatmap.png](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures/fig_role_specialization_heatmap.png) / [fig_role_specialization_heatmap.pdf](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures/fig_role_specialization_heatmap.pdf)

### 3.2 `OlympiadBench Maths`（160 题 Held-Out，`EXP-49B` 修正版 `90.62%`）4 大子学科拆解

| 子学科（Subfield） | 正确 / 总题数 | 正确率 |
| :--- | :---: | :---: |
| **Algebra（代数）** | `63 / 68` | **`92.65%`** |
| **Number Theory（数论）** | `23 / 25` | **`92.00%`** |
| **Combinatorics（组合）** | `40 / 45` | **`88.89%`** |
| **Geometry（几何）** | `19 / 22` | **`86.36%`** |
| **合计（Held-Out）** | **`145 / 160`** | **`90.62%`（并列第 1）** |

### 3.3 `MMLU-Pro`（160 题 Held-Out，`EXP-18` `76.88%`）14 个子学科拆解

| 子学科（Category） | 正确 / 总题数 | 正确率 | 子学科（Category） | 正确 / 总题数 | 正确率 |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `psychology` | `13 / 13` | `100.00%` | `physics` | `5 / 6` | `83.33%` |
| `computer science` | `9 / 9` | `100.00%` | `other` | `3 / 4` | `75.00%` |
| `economics` | `11 / 12` | `91.67%` | `chemistry` | `12 / 17` | `70.59%` |
| `business` | `10 / 11` | `90.91%` | `history` | `7 / 12` | `58.33%` |
| `biology` | `9 / 10` | `90.00%` | `law` | `7 / 14` | `50.00%` |
| `health` | `12 / 14` | `85.71%` | `engineering` | `5 / 10` | `50.00%` |
| `math` | `17 / 20` | `85.00%` | `philosophy` | `3 / 8` | `37.50%` |

---

## 4. EXP-50D：14 方法帕累托前沿图与真实拓扑案例对比图

1. **全量方法 Accuracy vs. Token 帕累托前沿图**：[fig_pareto_15methods.png](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures/fig_pareto_15methods.png) / [fig_pareto_15methods.pdf](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures/fig_pareto_15methods.pdf)
   - `DAG-DPO-ARG v2`（`1.20M` 平均 Token，`81.59%` 5 域宏平均）严格占据最左上角全局帕累托前沿，在所有 12 个多智能体方法中同时取得最高精度与最低 Token 消耗。
2. **真实案例拓扑对比图（`Mbpp/130 max_occurrences`）**：[fig_case_study_topology.png](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures/fig_case_study_topology.png) / [fig_case_study_topology.pdf](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures/fig_case_study_topology.pdf)
   - 直观对比官方原生（`5× Bug Fixer` 高度同质化冗余 → EvalPlus Strict Plus 失败）与 `DAG-DPO-ARG v2`（`Programming Expert → {Bug Fixer, Algorithm Designer, Project Manager}` 4 角色正交分工、0 重复 → Strict Plus 通过）。
