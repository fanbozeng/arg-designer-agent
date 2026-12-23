# EXP-76 实验对齐文档：同预算 `SC@k` 缩放曲线、零样本未见角色热招募与语义正交度量化

## 1. 分支与代码版本
- **当前 Git 分支**：`exp/dag-dpo-v2-pref-aug`（基线提交 `82982b5`）
- **新增脚本**：
  - `EXP-76A`：复用 `../GDesigner/experiments/run_strict_vanilla_cot.py`（`--mode sc5 --sc_samples 10 / 15`）
  - `EXP-76B`：`experiment/run_exp76b_unseen_role_injection.py`
  - `EXP-76C`：`experiment/run_exp76c_semantic_orthogonality.py`（纯本地零 API）

## 2. 数据集与切分口径
- **`EXP-76A`（同预算缩放曲线）**：`MMLU-Pro`（160 Held-Out）与 `AQuA-RAT`（214 Held-Out），与主表完全一致，共 `374` 题；分别运行 **`SC@10`** 与 **`SC@15`**，与已有 `Vanilla (SC@1)` 和 `SC@5` 拼成完整 `SC@1 → SC@5 → SC@10 → SC@15` 单模型缩放曲线。
- **`EXP-76B`（工作二零样本未见角色热招募）**：`MMLU-Pro`（160 Held-Out，覆盖物理、化学、生物、计算机、心理学、法律、经济、数学等多学科）。加载仅在 5 个基础角色上训好并冻结的 `OrthoDAG` 生成器权重（零重训、零参数改动），推理期动态向角色池注入 **5 个训练期从未见过的新专家**（`Physicist`、`Chemist`、`Biologist`、`Computer Scientist`、`Psychologist`），形成 `5 → 10` 角色池，实测：
  1. 冻结生成器对未见新角色的**零样本选中率与学科语义匹配度**；
  2. 160 题全集与 STEM 子集准确率变化、Token 消耗及角色重复率（验证仍为 `0/160`）。
- **`EXP-76C`（零 API 语义正交度与“去回音室”表征量化）**：直接读取硬盘已有实测推理日志（`MMLU-Pro` 与 `HumanEval+` 上的 `Complete`、`G-Designer`、`SparoDAG` 以及 `EXP-76B` 新日志），本地调用 `all-MiniLM-L6-v2` 对每题全部活跃专家回复编码，计算**队内两两平均余弦相似度（Semantic Redundancy）**与**回复表征矩阵有效秩（Effective Rank / Spectral Diversity）**。

## 3. 模型与 API 配置
- **LLM 底座**：`qwen-flash`，`BASE_URL = https://dashscope.aliyuncs.com/compatible-mode/v1`（读自本地 `.env`，严禁入库）
- **采样参数**：`temperature = 1.0`，`max_tokens = 1000`，`ENABLE_THINKING = false`，`seed = 42`
- **语义编码器**：本地 CPU `sentence-transformers/all-MiniLM-L6-v2`（`384` 维）

## 4. 产物保存路径（不入库）
- `results/exp76a_isotoken_sc/`、`logs/exp76/exp76a_sc.log`
- `results/exp76b_unseen_roles/`、`logs/exp76/exp76b_unseen_roles.log`
- `results/exp76c_semantic_orthogonality/summary.json`、`docs/figures/fig_exp76_isotoken_and_orthogonality.{png,pdf}`

## 5. 实验目的（直击顶会审稿人三大必杀质疑）
1. **回应 Iso-Token 质疑**：直接证明同等 Token 预算下，`SparoDAG` 与 `OrthoDAG` 严格突破单模型 `SC@k` 缩放上限；
2. **坐实 $O(1)$ 角色池热扩展价值**：证明冻结 `OrthoDAG` 不仅“能跑通”大角色池，而且真正能在零样本下精准招募未见学科专家并保持零重复；
3. **坐实“去回音室”表征机理**：以零 API 成本从信息论/表征空间证明稀疏无环与正交掩码显著压低了智能体回复冗余度。
