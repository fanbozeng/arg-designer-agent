# EXP-01：ARG-Designer 原版五域基线复现与诊断对齐文档

> **状态**：待用户确认（确认后开跑）  
> **创建时间**：2026-12-06  
> **目标**：在 `arg-designer-agent` 独立基线分支上，以与 `GDesigner` / `Agent-Q-Mix` 完全对齐的五域测试集与 `qwen-flash` 后端运行原版 ARG-Designer 三阶段流程，完整保存各域模型权重、指标汇总与逐题明细记录，为后续创新魔改提供基线对照与错题诊断依据。

---

## 1. 分支与代码版本

- **所属仓库**：`魔改idea/arg-designer-agent`
- **当前分支**：`exp/arg-designer-baseline`（从 `main` 切出；`main` 及其他仓库分支均保持不动）
- **核心运行脚本来源**：整合 `魔改idea/ARG-Designer-official/experiment/run_unified_5benchmarks.py`（原版三阶段流水线）及对应的 `mas_framework` 通用适配（`gpt_chat.py`、`llm_registry.py`、`graph.py`、`globals.py` 等）。

---

## 2. 数据集与切分口径（与五域基线完全对齐）

每个数据集统一取前 **40 条** 作为 Cold-Start / 训练样本（`TRAIN_SPLIT_SIZE = 40`），其余全部作为 **Held-out 测试集**，5 域测试集共计 **996 题**：

| 域 / 数据集 | 数据来源 | Cold-Start 样本 | Held-out 测试集 | 判题指标 |
| :--- | :--- | :---: | :---: | :--- |
| `aqua` | `GDesigner/datasets/aqua/aqua_test.jsonl` | 前 40 题 | **214 题** | Accuracy (A-J 单选) |
| `hotpotqa` | `GDesigner/datasets/new_benchmarks/hotpotqa_200.jsonl` | 前 40 题 | **160 题** | EM & F1（Cold-Start 阈值 `F1 >= 0.5`） |
| `humaneval_plus` | `evalplus.data.get_human_eval_plus()` | 前 40 题 | **124 题** | Pass@1 (`PyExecutor` 单测) |
| `mbpp_plus` | `evalplus.data.get_mbpp_plus()` | 前 40 题 | **338 题** | Pass@1 (`PyExecutor` 单测) |
| `mmlu_pro` | `GDesigner/datasets/mmlu_pro/mmlu_pro_200.jsonl` | 前 40 题 | **160 题** | Accuracy (A-J 单选) |

---

## 3. 模型与 API 配置

- **LLM 模型**：`qwen-flash`
- **API 端点 (`BASE_URL`)**：`https://ws-bjx663zx7bwrmebc.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`
- **API Key**：使用本地 `.env` 中已配置的 Key（尾号 `-mjA`，不入库）
- **推理参数**：
  - `LLM_TEMPERATURE = 1.0`
  - `ENABLE_THINKING = false`
  - `LLM_MAX_TOKENS = 1000`
- **Embedding 模型**：`sentence-transformers/all-MiniLM-L6-v2`（用于生成任务向量）
- **随机种子**：`seed = 42`

---

## 4. 三阶段训练与评测流程

1. **Stage 1 — Cold-Start 图收集**：
   - 在每个域前 40 条训练样本上，使用 3 种候选拓扑收集正样本图：
     - `("Chain", 3)`、`("Star", 4)`、`("FullConnected", 5)`
   - 节点角色：`humaneval_plus` / `mbpp_plus` 使用 `CodeWriting` + `FinalWriteCode`；`aqua` / `mmlu_pro` / `hotpotqa` 使用 `AnalyzeAgent` + `FinalRefer`
   - 通信轮数：`num_rounds = 2`，并发 `batch_size = 4`
2. **Stage 2 — 自回归图生成器训练 (`ARGDesigner`)**：
   - 训练集 / 验证集按 `9:1` 划分
   - 超参：`epochs = 40`，`lr = 1e-4`，`batch_size = min(8, max(2, saved_count // 4))`，`device = cpu`
   - 保存验证集最优权重 `best_model.pth`
3. **Stage 3 — 冻结模型推理与评测**：
   - 加载 `best_model.pth`，对每道 Held-out 测试题调用 `generate_graph` 生成拓扑（若采样空图则回退到 3 节点 Chain）
   - 通过 `TestGraph.arun(..., num_rounds=2)` 执行推理并判题记录

---

## 5. 单 Agent 严格对照基准（已对齐 `GDesigner/result/recheck/`）

本次 **不再重跑** 带自定义人设的旧版 `run_baselines.py`，直接采用 `GDesigner` 仓库 `run_strict_vanilla_cot.py`（无系统人设、`T=0.0` / `SC@5 T=1.0`）在同批 996 题 Held-out 上已跑出的严格单 Agent 基准作同表对照：

| 数据集（Held-out 题数） | Vanilla (`T=0.0`) | CoT (`T=0.0`) | SC@5 (`T=1.0`) |
| :--- | :---: | :---: | :---: |
| `aqua`（214 题） | 77.10% | 75.23% | 79.44% |
| `hotpotqa`（160 题） | EM 56.88% / F1 73.18% | EM 58.75% / F1 75.44% | EM 59.38% / F1 76.16% |
| `mmlu_pro`（160 题） | 64.38% | 58.75% | 68.75% |
| `humaneval_plus`（124 题） | Base 88.71% / Plus 82.26% | Base 78.23% / Plus 75.00% | Base 83.87% / Plus 78.23% |
| `mbpp_plus`（338 题） | Base 71.30% / Plus 71.60% | Base 81.95% / Plus 68.93% | Base 89.94% / Plus 74.56% |

---

## 6. 产物保存路径（本地保存，不提交 Git）

统一保存至 `魔改idea/arg-designer-agent/results/5domain_baseline/`：

- **模型权重与配置**：
  - `argdesigner_work_<benchmark>_seed42/model/best_model.pth`
  - `argdesigner_work_<benchmark>_seed42/model/configuration.txt`
- **Cold-Start 图缓存**：
  - `argdesigner_work_<benchmark>_seed42/cold_start/*.pt`
- **汇总指标**：
  - `argdesigner_<benchmark>_seed42_summary.json`（含 Acc / Reward、Solved / Total、平均节点数 `avg_nodes`、平均边数 `avg_edges`、Prompt/Completion/Total/Reasoning Tokens、API 调用次数）
- **逐题明细记录**：
  - `argdesigner_<benchmark>_seed42.json`（每道题的 TaskId、对错/EM/F1、Pred、Gold / Solution）
  - 代码域额外生成 `argdesigner_<benchmark>_seed42_samples.jsonl`（EvalPlus 格式）
- **基线诊断报告（实验完成后输出）**：
  - `docs/experiments/EXP_01_BASELINE_DIAGNOSIS.md`（汇总 5 域成绩、错题归因与 ARG-Designer 现存结构/性能问题，用于指导后续创新点设计）

---

## 7. 确认清单

- [x] API 配置（`qwen-flash` + 尾号 `-mjA` Key）无需修改
- [x] 单 Agent 对照采用 `GDesigner` 严格口径（不再使用旧 `run_baselines.py`）
- [ ] 确认后直接开跑五域 ARG-Designer 基线（保存权重 + 指标 + 逐题记录 + 诊断报告）
