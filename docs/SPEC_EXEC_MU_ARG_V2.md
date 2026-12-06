# EXEC-MU-ARG v2 正式方法规格书（完全体融合版）

> **名称**：`EXEC-MU-ARG` — **Execution-Aware Marginal-Utility Autoregressive Graph Expansion**
> **定位**：融合 v1 图结构生成核心模块（`F-DAGNN` + `OrthoCov` + `LambdaAdaLN` + 离线前缀 Bellman 备份）与 v2 实证发现（执行期 `logprobs` 置信度感知 + 同水平认知策略多样性 + 零初始化残差校准决策头），面向 CCF-A 顶会发表。

---

## 1. 问题定义与核心洞察（来自 EXP-01 ~ EXP-03 实证闭环）

现有多智能体拓扑生成方法（ARG-Designer、G-Designer、GPTSwarm 及我们 EXP-02 的纯执行前基线）存在三大根源性局限：
1. **执行前盲猜（Pre-Execution Blindness）**：在执行任何一次 LLM 推理前仅凭题干文本嵌入一次性生成整张图 $G=(V,E)$，无法感知单智能体是否已经高置信答对（在 HotpotQA 上引发负迁移，或在 MMLU-Pro 上过度扩编）。
2. **职业人设能力断层（Persona Capability Gap）**：传统 11 职业人设池（历史学家、律师、医生、`Fake` 等）在跨学科推理题上比通用主将低 7–10 个百分点，导致异构并行反被弱帮手拖累。
3. **小样本高自由度过拟合**：在每域 32–40 道训练题下，自由预测 $11 \times 2^t$ 边掩码的 OOC 率高达 98.8%。

**我们的解决方案（`EXEC-MU-ARG` 完全体）**：
将多智能体 DAG 构造建模为**闭环执行感知的序列边际效用决策过程**：
1. **锚定起点**：第 0 步固定执行通用强主将 `Knowlegable Expert`，零额外 API 费用采集其回答文本、token 数及逐 token `logprobs`（答案段熵、Top-1/Top-2 边际差、5% 分位对数概率、回复长度——在 MMLU-Pro 上区分单人对错的 AUROC 高达 **0.74–0.79**）。
2. **同水平认知策略多样性（Cognitive-Strategy Diversity）**：将帮手池从职业人设升级为全领域通用的 4 类互补认知策略角色（`Formal Deductive Reasoner`、`Alternative-Path Solver`、`Trap & Edge-Case Auditor`、`First-Principles Synthesizer`），消除能力断层（在 MMLU-Pro 上将 5 路并行+分歧裁判准确率从 71.25% 跃升至 **75.00%**，分歧题净涨 **+11.1%**）。
3. **统一融合图神经网络控制器（`ExecFDAGNNController`）**：直接复用 v1 核心模块：
   - **活节点表征**：每个已执行节点 $u \in V_t$ 的特征由「角色嵌入 + 实际回答文本嵌入 + `logprobs` 置信度特征」融合而成；
   - **双向拓扑编码（`F-DAGNN`）**：编码当前已执行的动态子图 $G_t=(V_t, E_t)$（区分 0 入边并行分支与多父汇合验证节点），输出全局池化 $\bar{\mathbf{g}}_t$ 与前沿叶节点池化 $\bar{\mathbf{f}}_t$；
   - **活回答正交覆盖（`Exec-OrthoCov`）**：对已执行节点的**实际推理文本嵌入**做 Tikhonov 阻尼正交投影，计算实时语义残差 $\delta_t^{\text{exec}} \in [0,1]$（衡量新帮手相对历史推理到底带来了多少正交新信息）；
   - **预算自适应调制（`LambdaAdaLN`）**：将连续成本系数 $\lambda$ 通过正弦位置编码与零初始化 `LambdaAdaLN` 注入图编码器与决策头；
   - **零初始化残差校准门控（Zero-Init Calibrated Residual Head）**：以 6 维实时执行特征（`logprobs` + 回复长度）训练的 L2 校准风险模型作为保底基座 $s_{\text{base}}(s_t; \lambda)$，由 `F-DAGNN + Exec-OrthoCov + LambdaAdaLN` 输出**零初始化残差修正** $\Delta_\theta(G_t, s_t; \lambda)$：
     $$Q_\theta(G_t, s_t, a; \lambda) = Q_{\text{base}}(s_t, a; \lambda) + \alpha \cdot \Delta_\theta(G_t, s_t, a; \lambda)$$
     其中输出层权重与偏置初始化为 0（$\Delta_{\theta_0} \equiv 0$），保证小样本训练起点严格等价于强校准基座，绝不退化，且在多域联合或大数据下可持续通过 `F-DAGNN + Exec-OrthoCov + LambdaAdaLN` 提升边际效用。

---

## 2. 精确图结构与动作空间

每道题动态生长一张规范 DAG $G_t = (V_t, E_t)$（$N_{\max} = 5$ 个解题节点 + 最多 1 个条件多父验证节点）：
- **Step 1（$t=1$）**：执行锚点主将 $v_0$（`Knowlegable Expert`），观测实时状态 $(G_1, s_1)$，由 `ExecFDAGNNController` 决策：
  - **`STOP`**（$N=1$，Solo Bypass，0 额外开销）；
  - **`EXPAND_COGNITIVE_PANEL`**（并行展开 4 个认知分工帮手 $v_1, v_2, v_3, v_4$，入边全为 0，无串行上下文污染；若 5 专家答案完全一致则 0 额外开销直接输出共识，仅在出现分歧时动态追加 1 个多父汇合节点 `Critic/Verifier` $v_5$，入边连向全部 5 个前沿叶节点）。
- **多步细粒度扩展模式（兼容逐节点扩展）**：控制器同样支持在每步 $t \in \{1,\dots,4\}$ 对 `{STOP, EXPAND_PARALLEL, EXPAND_VERIFY}` 输出 `F-DAGNN + Exec-OrthoCov + LambdaAdaLN` 残差 Q 值，可在全量 5 域联合训练时进行零 API 消融对比。

---

## 3. 净效用目标与离线训练

- **单题净效用**：
  $$U_\lambda(G) = S(G) - \lambda \cdot \frac{C_{\text{tok}}(G)}{C_{\text{ref}}}$$
  其中 $C_{\text{ref}}$ 固定为各域训练集上的满编多人参考图均值 token 数；主评测点 $\lambda_0 = 0.05$，同时报告 $\lambda \in \{0.0, 0.05, 0.15\}$ 帕累托曲线。
- **两段式稳健训练（防小样本过拟合）**：
  1. **阶段 1（校准风险基座）**：在各域 Train+Val 上用 L2 正则化逻辑回归拟合单人错误风险 $\hat{p}_{\text{err}}(s_1)$，并用闭式/默认校准边际效用构造保底基座 $Q_{\text{base}}$；
  2. **阶段 2（零初始化 `F-DAGNN + Exec-OrthoCov + LambdaAdaLN` 残差微调）**：冻结基座，仅对 `F-DAGNN + Exec-OrthoCov + LambdaAdaLN` 残差分支做强权重衰减 + 早停微调，在验证集净效用严格提升时才更新权重（否则保持零残差基座）。

---

## 4. 公平基线与消融矩阵（5 域 996 题统一标准）

| 组别 | 说明 |
|---|---|
| `Solo-Matched` | 固定 `Knowlegable Expert`（$N=1, T=0.2$） |
| `SC@3` / `SC@5` | 同角色 `Knowlegable Expert` 3/5 路并行多数投票（$T=0.2$） |
| `ARG-Designer` (EXP-01) | 原版已跑完的 5 域 996 题官方基线（无需重跑） |
| `PreExec Prefix-MU-ARG` (EXP-02) | 执行前图生成基线（HotpotQA & MMLU-Pro 已跑完） |
| `CogParallel-5` | 无门控满编 5 认知分工专家并行 + 分歧裁判 |
| **`EXEC-MU-ARG`（完全体）** | 认知分工 + `logprobs` + `F-DAGNN` + `Exec-OrthoCov` + `LambdaAdaLN` |
| **零 API 消融** | `w/o Cognitive Roles`、`w/o logprobs`、`w/o F-DAGNN Residual`、`w/o VERIFY` |
