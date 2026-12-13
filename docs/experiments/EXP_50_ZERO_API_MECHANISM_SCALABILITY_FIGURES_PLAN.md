# EXP-50 实验方案：0 API 顶会收官包（可扩展性压测 + 机理分析 + 论文高清插图套装）

## 1. 实验动机（对标 37 篇顶会论文实验全景清单）

对照本方向 37 篇代表论文（2023–2026，含 `ARG-Designer`、`G-Designer`、`OFA-MAS`、`HyperAgent`、`AGP`、`ACTS`、`AgentPrune`）的“2 基础盘 + 8 大扩展模块”清单，本文工作二（`DAG-DPO-ARG v2`）所有需要调用 LLM API 的核心实验已 100% 完备（6 大基准主实验、5 域 15/15 单调消融、4 域鲁棒性、996 题 `p<0.0001` 显著性、3-Seed 稳定性、跨模型 `qwen-plus`、跨代码集零样本、双年 `AIME` 迁移、超参灵敏度曲线）。

本实验（`EXP-50`）全程 **0 API 调用（¥0 费用，本地 CPU 约 1–2 分钟）**，一次性补齐 37 篇清单中审稿人最看重的最后 4 项**可扩展性、机理诊断与可视化插图**，使论文实验章节达到 ICLR / ICML / ACL 满分配置。

---

## 2. 四大 0-API 子实验与产出清单

### 子实验 50A：角色规模可扩展性压测（Extensibility Analysis）
- **对标论文**：`ARG-Designer` (Extensibility Analysis)、`G-Designer` (Scale-Up Overhead)
- **实验设计**：将候选专家角色池规模从 **`|R| ∈ {5, 10, 20, 50, 100}`** 逐级扩展，在本地 CPU 上实测 `DAG-DPO-ARG v2` (`StructDec`) 的：
  - 生成器参数量（Params）；
  - 内存峰值增量（RSS MB）；
  - 单题自回归生成 DAG 的平均推理延迟（ms/query，取 50 题均值）。
- **预期结论**：证明即使扩展至 100 个候选专家角色，生成器延迟仍维持在数十毫秒级（相对 LLM 推理秒级耗时 `< 1%`），无显存瓶颈。

### 子实验 50B：训练动态与 `node_loss_alpha` 梯度均衡机理曲线（Training Dynamics）
- **对标论文**：`HyperAgent`、`AGP`、`EXP-21`
- **实验设计**：基于现成 `results/exp36_code_plus_aligned/humaneval_plus/enriched_pool.pt` 与 `results/exp18_mmlu_pro/enriched_pool.pt`，本地 CPU 跑完完整 40 轮训练（SFT 25 轮 + Graph-DPO 15 轮），逐轮记录并绘制双联图（`fig_training_dynamics.png` / `.pdf`）：
  - **左图**：SFT Loss、DPO Loss 与好坏图对数似然间隔（Reward Margin $\Delta_{\text{DPO}}$）随 Epoch 的平滑收敛曲线；
  - **右图**：`node_loss_alpha = 0.2`（原版失衡，边/节点梯度比 `9.2×` 导致 `P(STOP)` 塌缩）vs `node_loss_alpha = 0.5`（本文 50-50 均衡，梯度比 `~1.0×` 稳态收敛）的机理对比图。

### 子实验 50C：5 域角色激活分布热力图 + 学科难度分层表（Behavioral & Stratified Analysis）
- **对标论文**：`OFA-MAS` (MoE Expert Heatmap)、`ACTS` (Action Heatmap)、`GraphScout` (Stratified Analysis)
- **实验设计**：直接读取 5 大基准（996 题）+ `OlympiadBench Maths`（160 题）已落盘的逐题评测 JSON（0 API）：
  - 绘制 **5 域角色专业化激活热力图（`fig_role_specialization_heatmap.png` / `.pdf`）** + 角色重复率对比柱状图（本文 `0 / 996 = 0.0%` vs 官方 `48.3%`）；
  - 输出 **`OlympiadBench Maths` 按数学子领域（Algebra / Combinatorics / Geometry / Number Theory）** 与 **`MMLU-Pro` 按学科类别** 的分层准确率表。

### 子实验 50D：论文核心主图套装（Pareto 气泡图 + 真实拓扑 Case Study 对比图）
- **对标论文**：31/37 篇必画帕累托图 + 26/37 篇必画拓扑可视化
- **产出两张 300 DPI 顶会级高清插图（PNG + 矢量 PDF）**：
  1. **`fig_pareto_15methods.png` / `.pdf`**：15 个方法在 5 域 996 题上的 **F1 宏平均准确率 vs 5 域均 Token 消耗帕累托前沿气泡图**，直观突出工作二（`81.59% / ~1.20M`）与工作一（`80.46% / 1.49M`）双双立于 Pareto 绝对左上角前沿；
  2. **`fig_case_study_topology.png` / `.pdf`**：基于 `EXP-43` 抽出的真实 `MBPP+` 案例（`Mbpp/130 max_occurrences` & `Mbpp/145 max_Abs_Diff`），左右并排绘制 **官方原生 `ARG-Designer`（`5× Bug Fixer` 同质复读机，Strict Plus FAIL）** vs **本文 `DAG-DPO-ARG v2`（4 角色正交互补 DAG，Strict Plus PASS）** 的有向通信图。

---

## 3. 成本、耗时与产物路径

- **API 调用数 & 费用**：**`0` 次调用，¥0 元人民币**
- **预计耗时**：本地 CPU 约 **1–2 分钟**
- **独立脚本与输出**：
  - 脚本：`experiment/run_exp50_zero_api_polish_and_figures.py`
  - 数值结果：`results/exp50_zero_api_polish/summary.json`
  - 高清插图目录：`docs/figures/`（每张图同时输出 `300 DPI PNG` + 矢量 `PDF`，可直接插入 LaTeX / Word / PPT）
  - 总结报告：`docs/experiments/EXP_50_ZERO_API_MECHANISM_SCALABILITY_REPORT.md`
