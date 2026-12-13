# EXP-49 实验方案：`DAG-DPO-ARG v2` 在 `OlympiadBench Maths`（竞赛数学）上的受控实测

## 1. 实验目标

在全新高难竞赛数学基准 **`OlympiadBench Maths`**（`GDesigner/datasets/new_benchmarks/olympiad_maths_en_200.jsonl`，200 题）上，以与工作一已跑完的 9 个对比方法 **100% 相同的受控评测协议与三层判分器**，实测本文工作二 **`DAG-DPO-ARG v2`** 的准确率与推理成本。

---

## 2. 实验配置（100% 对齐工作一口径 + 工作二统一超参）

| 配置项 | 设定值 |
| :--- | :--- |
| **数据集文件** | `GDesigner/datasets/new_benchmarks/olympiad_maths_en_200.jsonl`（共 200 题） |
| **严格防泄题划分** | 前 **30 题**（`[0:30]`）构造偏好池训练（与 `EXP-18/36/38` 保持一致，0 接触验证/测试题）；后 **160 题**（`[40:200]`）严格隔离 Held-Out 冻结评测 |
| **底座与采样** | `qwen-flash`、`ENABLE_THINKING = false`、`temperature = 1.0`、`max_tokens = 4096`、`num_rounds = 2`、`seed = 42` |
| **提示词与决策节点** | 100% 逐字复用工作一 `MathCompPromptSet`（`AnalyzeAgent` + `FinalRefer`，要求最终化简答案放入 `\boxed{...}`） |
| **干净 5 数理角色池** | 与 `EXP-38` (`AQuA`) 完全一致：`Mathematician`, `Programmer`, `Economist`, `Knowlegable Expert`, `Critic`（0 污染角色） |
| **偏好池构建（30 题）** | 每题 6 条正交无重复候选链（3 条 2 节点 + 3 条 3 节点，共 180 候选图），用三层官方判分器打分 |
| **模型与训练超参** | 100% 沿用 `EXP-18/36/38` 统一超参：`use_struct_dec=True`, `sft=25`, `dpo=15`, `lr=1e-4`, `beta=0.15`, `lam_pop=0.05`, `node_loss_alpha=0.5`, `no_repeat_roles=True` |
| **三层防漏判分器** | 100% 逐字复用 `GDesigner/experiments/run_transfer_benchmarks.py` 的 `math_exact_match()`（去 `<answer>` + `\%`/`^{\circ}` LaTeX 归一化 + 官方 `MathJudger` + `SymPy`） |

---

## 3. 费用、耗时与工程隔离保障

- **API 调用数估算**：
  - 训练偏好池构建：`30 题 × 6 候选图`（平均 2.5 节点 × 2 轮 + 1 决策 = 6 次/图）≈ **`1,080` 次**
  - Held-Out 160 题评测：`160 题 × ~7–9 次/题` ≈ **`1,120–1,440` 次**
  - **合计**：约 **`2,200–2,500` 次** `qwen-flash` 调用（因 `max_tokens=4096` 竞赛推导较长，预计总 Token 约 `3.5M–4.5M`）
- **预计费用**：约 **¥3.5–4.5 元人民币**
- **预计耗时**：约 **10–15 分钟**
- **零覆盖与断点续跑**：
  - 独立脚本：`experiment/run_exp49_olympiad_maths.py`
  - 独立目录：`results/exp49_olympiad_maths/`（绝不修改 `GDesigner` 或已有任何实验目录）
  - 训练池（每 20 候选）与测试集（每 20 题）均自动落盘断点保存并实时打印准确率、累计 Token 与耗时。
- **预期产出**：完成后生成报告 `docs/experiments/EXP_49_OLYMPIAD_MATHS_REPORT.md`，并与工作一已跑完的 9 个方法（`Vanilla`、`SC@5`、`Star`、`Chain`、`Random`、`Debate`、`DyLAN`、`G-Designer`、工作一 `Ours`）直接横评对比！
