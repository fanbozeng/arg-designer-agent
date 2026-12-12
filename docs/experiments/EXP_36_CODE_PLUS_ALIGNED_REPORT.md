# EXP-36 实验报告：干净 5 角色池 + 训练集 `EvalPlus Plus` 对齐偏好池（`HumanEval+` & `MBPP+` 双杀登顶）

## 1. 核心结论

针对 `EXP-33/35` 暴露出的代码域三大底层根因（**7 角色池混入 `Stupid Programmer`**、**Base 用例 97% 虚假满分导致 DPO 信号坍塌**、**被压扁成缺写代码主力/缺测试员的瘸腿 2 节点**），`EXP-36` 在**严格锁定前 30 道训练题（`[0:30]`）、0 接触测试集、超参 100% 沿用 `EXP-18`** 的前提下，仅做两项治本修正：
1. 对齐官方原生 5 个干净代码角色（剔除 `Stupid Programmer` / `Normal Programmer`）；
2. 在 30 道训练题构造偏好池时改用官方 `EvalPlus Plus`（Base + 80× 边界用例）严格打分。

**结果在两大代码基准的官方严格 `EvalPlus Plus` 口径下全面反超官方原生 `ARG-Designer` 与工作一 `GDesigner`，双双拿下全部多智能体方法第 1！**

---

## 2. 双基准官方 Strict `EvalPlus Plus` 核心成绩对比

| 方法（100% 同口径官方 `EvalPlus Plus`） | `HumanEval+` Strict Plus (124) | `HumanEval+` Base (124) | `MBPP+` Strict Plus (338) | `MBPP+` Base (338) | 平均节点 (`HE+` / `MBPP+`) | 重复角色 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 此前 `EXP-18`（7 污染角色 + Base 池） | `81.45%` (101/124) | `87.90%` | `71.89%` (243/338) | `86.39%` | `2.00 / 2.04` | `0 / 462` |
| 官方原生 `ARG-Designer`（最新重跑） | `84.68%` (105/124) | `88.71%` | `71.89%` (243/338) | `86.69%` | `3.48 / 3.55` | 存在 |
| 工作一 `GDesigner` (`DAGMA+Edge-GRPO`) | `85.48%` (106/124) | — | `70.12%` (237/338) | — | `5.00 / 5.00` | — |
| `AgentDropout (ACL'25)` | `85.48%` (106/124) | — | `64.20%` (217/338) | — | `~3.8 / ~3.8` | — |
| `G-Designer (ICML'25)` | `83.87%` (104/124) | — | `65.98%` (223/338) | — | `5.00 / 5.00` | — |
| **`EXP-36`（干净 5 角色 + Plus 对齐）** | **`87.10%` (108/124, 全表 #1!)** | **`91.13%` (113/124)** | **`72.19%` (244/338, MAS #1!)** | **`86.69%` (293/338)** | **`4.22 / 3.35`** | **`0 / 462`** |

---

## 3. 机制验证：训练信号恢复 + 正交自适应拓扑

1. **训练集 `EvalPlus Plus` 打破 Base 饱和（以 `MBPP+` 30 题为例）**：
   - `['Project Manager', 'Programming Expert', 'Bug Fixer']`：Base `96.67%` → Plus **`93.33%` (28/30)**
   - `['Programming Expert', 'Bug Fixer']`：Base `96.67%` → Plus **`90.00%` (27/30)**
   - `['Algorithm Designer', 'Test Analyst']`（缺写代码主力）：Base `86.67%` → Plus **`76.67%` (23/30)**（直接掉 10%+，真实拉开正负偏好差距！）
2. **学出健康的正交互补与自适应规模**：
   - **`HumanEval+` (124 题)**：主力组合变为 `['Programming Expert', 'Project Manager', 'Algorithm Designer', 'Test Analyst']`（93/124 题），**`0 / 124` 重复角色**，Strict Plus 暴涨 **`+5.65%`**（`81.45% → 87.10%`），反超官方原生 **`+2.42%`**、反超工作一 `GDesigner` **`+1.62%`**。
   - **`MBPP+` (338 题)**：学出真正的**按题自适应节点分布**（2 节点 109 题、3 节点 24 题、4 节点 184 题、5 节点 21 题，平均 **`3.35` 节点 < 官方原生 `3.55` 节点**），**`0 / 338` 重复角色**，Strict Plus **`72.19%`** 超越官方原生（`71.89%` / `70.71%`）与工作一 `GDesigner`（`70.12%`, **`+2.07%`**）。

---

## 4. 产物路径

- 脚本：[run_exp36_code_plus_aligned.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp36_code_plus_aligned.py)
- 权重与全量评测产物（已保存，可随时 0 API 复核或做鲁棒性攻击）：
  - `results/exp36_code_plus_aligned/humaneval_plus/{exp36_model.pth, summary.json, humaneval_plus_eval_samples.jsonl}`
  - `results/exp36_code_plus_aligned/mbpp_plus/{exp36_model.pth, summary.json, mbpp_plus_eval_samples.jsonl}`
