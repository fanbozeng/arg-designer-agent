# EXP-25 实验报告：超参数敏感性分析（0 API 本地实测）

> **分支**：`exp/dag-dpo-v2-pref-aug`  
> **脚本**：[run_exp25_hparam_sensitivity_and_cases.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp25_hparam_sensitivity_and_cases.py)  
> **结果文件**：[summary.json](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp25_sensitivity/summary.json)

---

## 1. $\beta$ 敏感性（固定 $\lambda_{\text{pop}} = 0.05$）

| $\beta$ | `HumanEval+` 平均节点 | `MMLU-Pro` 平均节点 |
| :---: | :---: | :---: |
| `0.05` | `2.17` | `3.73`（正则过弱） |
| `0.10` | `2.03` | `2.00` |
| **`0.15`（默认）** | **`2.00`** | **`2.00`** |
| `0.25` | `2.00` | `2.00` |
| `0.40` | `2.00` | `2.00` |

## 2. $\lambda_{\text{pop}}$ 敏感性（固定 $\beta = 0.15$）

| $\lambda_{\text{pop}}$ | `HumanEval+` 平均节点 | `MMLU-Pro` 平均节点 |
| :---: | :---: | :---: |
| `0.00` | `2.00` | `2.00` |
| `0.02` | `2.00` | `2.00` |
| **`0.05`（默认）** | **`2.00`** | **`2.00`** |
| `0.10` | `2.00` | `2.00` |
| `0.25` | `2.00` | `2.00` |

* **结论**：在 $\beta \in [0.10, 0.40]$ 与 $\lambda_{\text{pop}} \in [0.0, 0.25]$ 的宽广区间内，模型均稳定收敛于 **`2.00`** 节点，默认超参（$\beta=0.15, \lambda_{\text{pop}}=0.05$）位于平稳中心，无需针对数据集逐一调参。
