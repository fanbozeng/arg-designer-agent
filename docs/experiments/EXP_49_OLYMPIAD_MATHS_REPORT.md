# EXP-49 实验报告：`DAG-DPO-ARG v2` 在 `OlympiadBench Maths`（160 题 Held-Out）上的受控实测

## 1. 实验设置（100% 对齐工作一 9 方法受控口径）

- **数据集与防泄题切分**：`GDesigner/datasets/new_benchmarks/olympiad_maths_en_200.jsonl`（前 **30 题 `[0:30]`** 构造干净 5 数理角色偏好池训练，后 **160 题 `[40:200]`** 严格隔离 Held-Out 冻结评测）。
- **推理与判分协议**：`qwen-flash`、`ENABLE_THINKING = false`、`T = 1.0`、`max_tokens = 4096`、`num_rounds = 2`、`seed = 42`，逐字复用工作一 `MathCompPromptSet` 与三层防漏判分器（去 `<answer>` + `\%`/`^{\circ}` 归一化 + 官方 `MathJudger` + `SymPy`）。
- **模型与超参**：沿用 `EXP-18/36/38` 统一超参（`use_struct_dec=True`, `sft=25`, `dpo=15`, `lr=1e-4`, `beta=0.15`, `lam_pop=0.05`, `no_repeat_roles=True`）。

---

## 2. 10 方法横向对比表（`OlympiadBench Maths` 160 题 Held-Out）

| 方法类别 | 方法 | 准确率 (160 题) | 规模 / 成本特点 |
| :--- | :--- | :---: | :--- |
| 单模型 (`T=0`) | Vanilla | `66.25%` | 1 节点 |
| 动态路由 | DyLAN (COLM'24) | `71.88%` | `2.58M` Token |
| 单模型采样 | SC@5 (CoT×5) | `72.50%` | 5 次独立采样 |
| 固定拓扑 | LLM-Debate | `84.38%` | 5 节点全员辩论 |
| 固定拓扑 | Random | `84.38%` | 5 节点随机图 |
| 固定拓扑 | Chain | `85.00%` | 5 节点链式 |
| 固定拓扑 | Star | `86.88%` | 5 节点星型 |
| 可学习 SOTA | G-Designer (ICML'25) | `90.62%` | 5 节点高耗散 |
| 工作一 | GDesigner (`ours_fixed4096` / `ours_seed42`) | `90.62%` / `84.38%` | 5 节点剪枝 |
| **工作二（本文）** | **`DAG-DPO-ARG v2` (`EXP-49B`)** | **`90.62%` (145/160)** | **`2.00` 节点 / `2.10M` Token / `800` API / `0` 重复角色（并列第 1，仅用 2 节点！）** |

---

## 3. 核心结论（两轮排雷：`85.62% → 89.38% → 90.62%`）

1. **排雷 1 — 判分环境修复（`85.62% → 89.38%`，0 API 救回 6 题）**：初版运行在 `ARG-Designer/.venv` 缺少 `antlr4-python3-runtime`，导致 `MathJudger` 与 `sympy.parsing.latex` 静默报错，将 6 道数学上 100% 等价的答案误判为 `0`（如 `62.5%` vs `0.625`、`4\pi^{2}-1` vs `4\pi^2 - 1`）。切回 `GDesigner/.venv` 后立升 `89.38%`（143/160）。
2. **排雷 2 — 训练超时修复（`EXP-49B`：`89.38% → 90.62%`，补齐 64 条 3 节点轨迹）**：初版 `timeout=180` 在 `max_tokens=4096` 长思考下误杀 64/90 条 3 节点训练样本；`EXP-49B` 放宽至 `timeout=600` 并在全流程启用官方 `MathJudger`，离线偏好对由 `36` 增至 `60`（3 节点组合最高达 `46.67%` 训练集胜率），最终在 160 题 Held-Out 上达到 **`90.62%`（145/160）**，**并列全场第 1**！
3. **4 大子学科全线破 86%**：
   - **Algebra（代数）**：`63 / 68`（**`92.65%`**）
   - **Number Theory（数论）**：`23 / 25`（**`92.00%`**）
   - **Combinatorics（组合）**：`40 / 45`（**`88.89%`**）
   - **Geometry（几何）**：`19 / 22`（**`86.36%`**，较 `EXP-49` 提升 `+9.09%`）
4. **极致能效**：仅用 **`2.00` 节点**（vs 其余 90.62% 方法的 **5 节点**）、**`2.10M` Token**、**`800` API**、**`0 / 160` 重复角色**，即追平 5 节点天花板，大幅反超 `Vanilla`（`+24.37%`）、`DyLAN`（`+18.74%` 且省 `18.6%` Token）、`SC@5`（`+18.12%`）、`LLM-Debate`/`Random`（`+6.24%`）、`Chain`（`+5.62%`）和 `Star`（`+3.74%`）。

---

## 4. 产物路径
- 脚本：[run_exp49_olympiad_maths.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp49_olympiad_maths.py)
- 修正版产物（`90.62%`）：`results/exp49b_olympiad_maths_fixed/{exp49_model.pth, summary.json, olympiad_eval_per_task.json}`
- 初版产物（`89.38%` 复核）：`results/exp49_olympiad_maths/{exp49_model.pth, summary.json, olympiad_eval_per_task.json}`
