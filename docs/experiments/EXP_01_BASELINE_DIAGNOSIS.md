# EXP-01：ARG-Designer 原版五域基线评测汇总与问题诊断报告

> **实验日期**：2026-12-06  
> **分支**：`exp/arg-designer-baseline`（仓库：`魔改idea/arg-designer-agent`）  
> **对齐文档**：`docs/experiments/EXP_01_ARG_DESIGNER_5DOMAIN_BASELINE.md`  
> **LLM 后端**：`qwen-flash`（`enable_thinking=false`、`temperature=1.0`、`max_tokens=1000`、`seed=42`）

---

## 一、五域完整评测成绩与同表对比

下表将本次实测的 **ARG-Designer（原版三阶段）** 与 `GDesigner/result/recheck/` 中同批 996 题 Held-out 的严格单 Agent 基准（`Vanilla` / `CoT` / `SC@5`）进行同表对比：

| 数据集（Held-out 题数） | Vanilla (`T=0.0`) | CoT (`T=0.0`) | SC@5 (`T=1.0`) | **ARG-Designer (本轮实测)** | 平均节点 / 边 | 评测总 Tokens（API 调用） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AQuA**（214 题） | 77.10% | 75.23% | 79.44% | **88.32%** (`189/214`) | 3.71 / 2.71 | 2,585,941 (`1,804`) |
| **MMLU-Pro**（160 题） | 64.38% | 58.75% | 68.75% | **75.63%** (`121/160`) | 3.98 / 2.98 | 2,675,328 (`1,434`) |
| **HotpotQA**（160 题） | EM 56.88% / F1 73.18% | EM 58.75% / F1 75.44% | EM 59.38% / F1 76.16% | **EM 53.13%** (`85/160`) / **F1 69.23%** | 4.16 / 3.16 | 3,239,852 (`1,490`) |
| **HumanEval+**（124 题） | Base 88.71% / Plus 82.26% | Base 78.23% / Plus 75.00% | Base 83.87% / Plus 78.23% | **89.52%** (`111/124`, EvalPlus 断言) | 4.23 / 3.23 | 764,329 (`1,066`) |
| **MBPP+**（338 题） | Base 71.30% / Plus 71.60% | Base 81.95% / Plus 68.93% | Base 89.94% / Plus 74.56% | **79.29%** (`268/338`, EvalPlus 断言) | 4.33 / 3.33 | 1,542,967 (`3,262`) |
| **五域合计**（996 题） | — | — | — | 权重与明细已全量落盘 | 3.71–4.33 | **10,808,417** (`9,056`) |

---

## 二、产物落盘清单（本地 `results/5domain_baseline/`，已配置 `.gitignore` 不入库）

- **模型权重与配置**（5 个域全部保存最优验证集 checkpoint）：
  - `argdesigner_work_<benchmark>_seed42/model/best_model.pth`
  - `argdesigner_work_<benchmark>_seed42/model/configuration.txt`
- **Cold-Start 图缓存**：`argdesigner_work_<benchmark>_seed42/cold_start/*.pt`
- **汇总指标**：`argdesigner_<benchmark>_seed42_summary.json`
- **逐题明细记录**（含每题预测、标准答案、对错、生成节点数/边数/角色列表）：
  - `argdesigner_<benchmark>_seed42.json`
  - 代码域 EvalPlus 样本：`argdesigner_humaneval_plus_seed42_samples.jsonl`、`argdesigner_mbpp_plus_seed42_samples.jsonl`

---

## 三、基线拓扑与错题数据分析：暴露出的 5 大核心问题

通过对 996 题逐题日志的统计，原版 ARG-Designer 存在以下**明确、可量化的结构性缺陷**，也是后续创新魔改的直接切入点：

### 问题 1：单向退化为“稀疏树/链”（`Edges == Nodes - 1` 恒成立）
- **实测现象**：5 个域共 996 道题中，**100% 的生成图都严格满足 `Edges == Nodes - 1`**（例如 3 节点必为 2 条边，4 节点必为 3 条边，5 节点必为 4 条边），没有任何环路、跨层交叉验证边或稠密子图。
- **根因**：自回归逐节点连边解码器（`generate_graph`）在当前训练方式下退化为生成单向生成树，无法表达“多路并行推理 + 交叉核验”拓扑。

### 问题 2：HotpotQA 严重负增益——“节点越多、错得越多”
- **实测现象**：在 **HotpotQA** 上，ARG-Designer 整体 **EM 53.13% / F1 69.23%**，**全面低于单 Agent Vanilla（EM 56.88% / F1 73.18%）与 CoT（EM 58.75% / F1 75.44%）**，同时耗费 **324 万 tokens**（Vanilla 的 **13.4 倍**）。
- **按节点数拆解**：
  - `3 节点`（53 题）：**EM 60.4%** / F1 70.0%
  - `4 节点`（29 题）：**EM 51.7%** / F1 72.1%
  - `5 节点`（78 题）：**EM 48.7%** / F1 67.6%（比 3 节点暴跌 **11.7 个百分点**！）
- **根因**：在事实抽取/多跳问答任务中，过多 Agent 多轮接力会引入**幻觉放大与细节漂移**；而生成器却把近一半题目（78/160）分配了 5 节点。

### 问题 3：严重的角色坍缩与域错配（Role Collapse & Domain Mismatch）
- **实测现象**：
  - 在数学推理集 **AQuA** 上，高频角色竟是 `Critic`（346 次）、`Historian`（197 次）、`Mathematician`（134 次）——“历史学家”出现次数甚至高于“数学家”；
  - 在 **HotpotQA** 上同样被 `Critic`（347 次）、`Historian`（133 次）、`Mathematician`（64 次）主导；
  - 在 **MBPP+** 上 `Algorithm Designer`（674 次）和 `Bug Fixer`（597 次）占绝对主导，而 `Programming Expert` 仅出现 37 次。
- **根因**：Cold-Start 阶段使用固定候选拓扑采样，Stage 2 仅做纯有监督 MLE（Cross-Entropy）拟合正样本，模型直接记住了“高频通用角色偏置”，无法根据题干语义做精准的角色分工。

### 问题 4：无难度感知与代价约束（过度消费 Token）
- **实测现象**：五域共消耗 **10,808,417 tokens**（单 Agent Vanilla 合计仅 ~72.4 万 tokens，**高出约 14.9 倍**）。
- **典型冗余**：在 **MBPP+** 上，56.2% 的题目（190/338）被分配了 5 节点，但其通过率（**80.0%**）与 3 节点（80/338，**80.0%**）**完全持平**，多出来的 2 个节点纯属无效算力浪费。

### 问题 5：Cold-Start 纯模仿学习上限低（缺乏负样本对比与执行反馈闭环）
- **根因总结**：原版 ARG-Designer 的 Stage 2 完全依赖 Stage 1 保留的正样本图做教师强制（Teacher-Forcing）交叉熵训练：
  1. 简单题上 `Chain-3`、`Star-4`、`FullConnected-5` 往往同时做对并同时入库，导致大模型图被系统性高估；
  2. 训练过程**看不到错题（负样本）**，也不知道某条边/某个角色是否真正带来精度提升或只是增加 Token 开销；
  3. 对话轮数 `num_rounds` 写死为 2，无法根据任务不确定性提前早停。

---

## 四、后续创新方向建议（基于上述诊断）

1. **代价感知 / 难度感知图生成（Cost-Aware & Complexity-Aware Generation）**：在图生成目标中引入准确率-Token 帕累托奖励（或用强化学习/DPO/GRPO 替代纯 MLE 模仿），惩罚简单题盲目生成 5 节点。
2. **正负样本对比 / 奖励反馈微调**：利用 Cold-Start 中失败图与成功图的对比信号，抑制“多节点幻觉放大”（重点修复 HotpotQA 5 节点退化问题）。
3. **非树结构与角色路由解耦**：打破 `E = N - 1` 的树状瓶颈，允许针对任务语义动态路由专业角色并建立验证闭环（如 `Solver -> Verifier` 反馈边），消除 `Historian` 乱入数学题的角色坍缩。
