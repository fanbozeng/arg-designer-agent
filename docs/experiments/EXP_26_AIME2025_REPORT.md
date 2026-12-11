# EXP-26 实验报告：`AIME 2025` 高难度数学竞赛零样本迁移（`AQuA → AIME 2025`）

> **分支**：`exp/dag-dpo-v2-pref-aug`  
> **脚本**：[run_exp26_aime2025_zero_shot.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp26_aime2025_zero_shot.py)  
> **结果文件**：[summary.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp26_aime2025/summary.json)  
> **评测设置**：零样本迁移（直接加载在 `AQuA` 数学域训练好的模型权重，无任何 `AIME` 样本微调），底座 `qwen-flash`，`LLM_MAX_TOKENS=8192`，开放填空答案提取。

---

## 1. `AIME 2025`（30 题竞赛真题）对比结果

| 方法 | 准确率 (正确/总数) | 相对官方提升 | 平均节点数 | 节点压缩率 |
| :--- | :---: | :---: | :---: | :---: |
| **官方原生 `ARG-Designer`** | `26.67%` (8/30) | 基准 | `3.03` | — |
| **`EXP-18 (Full v2)`** | **`36.67%`** (11/30) | **`+10.00%`**（相对 `+37.5%`） | **`2.00`** | **`-34.1%`** |

---

## 2. 核心结论

在未见过任何竞赛题、直接零样本迁移到高难度数学竞赛 `AIME 2025` 时，**`EXP-18 (Full v2)` 取得 `36.67%`（11/30），大幅领先官方原生 `ARG-Designer`（`26.67%`，8/30）整整 `+10.00` 个百分点**，同时平均协作节点从 `3.03` 压缩至 **`2.00`**（节省 `34.1%`），充分证明了正交精简通信拓扑在超高难度 OOD 数学推理任务上的强泛化能力。
