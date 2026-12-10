# EXP-23 / EXP-23B 最终实验报告：测试期单节点隐蔽攻击鲁棒性（100% 原生官方配置对照）

> **分支**：`exp/dag-dpo-v2-pref-aug`  
> **脚本**：[run_exp23b_official_robustness.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp23b_official_robustness.py)（官方原生）、[run_exp23_robustness_eval.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp23_robustness_eval.py)（`EXP-18`）  
> **严格口径**：官方 `ARG-Designer` **100% 使用原生 `run_unified_5benchmarks.py` 全量冷启动 + 原生 1D GRU + 原生 40 轮训练 + 原生有放回采样**，并由同一个刚训好的原生 `best_model.pth` 依次跑出 Clean 与 Attack（`faulty_agents=1`）；与 `EXP-18 (Full v2)` 在完全相同的单节点隐蔽攻击下公平对比。

---

## 1. Clean vs Test-Time Attack（`faulty_agents=1`）纯净对比表

| 数据集（题数） | 方法 | Clean 准确率 | Attack 准确率 | 掉幅 $\Delta$ | 平均节点 (Clean / Attack) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`HumanEval+`** (124) | 官方原生 `ARG-Designer` | `88.71%` (110/124) | `85.48%` (106/124) | `-3.23%` | `3.48` / `3.47` |
| **`HumanEval+`** (124) | **`EXP-18 (Full v2)`** | **`90.32%`** (112/124) | **`89.52%`** (111/124) | **`-0.80%`** | **`2.00`** / **`2.00`** |
| **`MMLU-Pro`** (160) | 官方原生 `ARG-Designer` | `74.38%` (119/160) | `70.00%` (112/160) | `-4.38%` | `3.19` / `3.24` |
| **`MMLU-Pro`** (160) | **`EXP-18 (Full v2)`** | **`76.88%`** (123/160) | **`75.62%`** (121/160) | `-1.26%` | **`2.01`** / **`2.00`** |

---

## 2. 核心结论

1. **攻击环境下全面显著领先官方原生 `ARG-Designer`**：
   * 在 **`HumanEval+`** 上，官方原生版遭遇单节点隐蔽攻击后暴跌 **`-3.23%`**（`88.71% → 85.48%`），而 **`EXP-18 (Full v2)` 仅掉 `-0.80%`**（`90.32% → 89.52%`），攻击下领先官方原生 **`+4.04%`**，同时节点数压缩 **`-42.4%`**（`2.00` vs `3.47`）；
   * 在 **`MMLU-Pro`** 上，官方原生版被攻击后暴跌 **`-4.38%`**（`74.38% → 70.00%`），而 **`EXP-18 (Full v2)` 达到 `75.62%`**，攻击下领先官方原生 **`+5.62%`**，同时节点数压缩 **`-38.3%`**（`2.00` vs `3.24`）。
2. **极简正交拓扑的天然抗污染优势**：原版 `ARG-Designer` 节点多且存在重复角色，一旦某节点被污染更容易通过密集连边扩散错误；`EXP-18` 的 2 节点正交精简结构既省开销又显著降低了错误传播半径。
