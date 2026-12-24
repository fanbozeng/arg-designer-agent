# 第二章 理论基础与相关技术

本章系统介绍本文后续两类多智能体通信拓扑优化算法（第三章 `SparoDAG`、第四章 `OrthoDAG`）与工程平台（第五章 `TopoOpt-MAS`）所依赖的基础理论、核心数学工具与受控模型选型依据。

## 2.1 大语言模型多智能体通信图建模

### 2.1.1 问题定义与时空通信图形式化

给定任务查询 $Q$ 以及候选专家角色池 $\mathcal{R} = \{r_1, \dots, r_{|\mathcal{R}|}\}$，每个专家角色均由一段自然语言职责描述定义，并通过轻量级句子编码器映射为固定维度的语义嵌入向量 $\mathbf{e}_r \in \mathbb{R}^{d_0}$。一个含 $n$ 个活跃专家节点的多智能体通信拓扑可形式化为带角色标注的有向无环图（Directed Acyclic Graph, DAG）：
$$G = (\mathcal{V}, \mathcal{E}, \phi), \qquad \mathcal{V} = \{v_1, \dots, v_n\}, \qquad \mathcal{E} \subseteq \mathcal{V} \times \mathcal{V}$$
其中 $\phi: \mathcal{V} \to \mathcal{R}$ 为每个节点指派具体专家角色，有向边 $(v_i, v_j) \in \mathcal{E}$ 表示智能体 $v_i$ 的输出消息将作为上下文输入传递给智能体 $v_j$。

在多轮协同执行（共 $T$ 轮，解码采样温度统一记作 $\tau$）过程中，多智能体交互天然构成一张**时空通信图（Spatio-Temporal Communication Graph）**：
- **空间边（Spatial Edges, $\mathcal{E}_s^{(t)}$）**：连接同一轮次 $t$ 内的上游发送者与下游接收者，要求 $\mathcal{E}_s^{(t)}$ 严格无环，从而可沿拓扑序依次完成节点推理；
- **时序边（Temporal Edges, $\mathcal{E}_t$）**：将各活跃节点在第 $t-1$ 轮自身的历史输出延续至第 $t$ 轮上下文，支撑迭代自我修正；
- **最终决策聚合节点（Decision Node, $v_{\text{dec}}$）**：在全部协作轮次结束后，汇总所有参与推理的活跃专家最终回复，经统一聚合规则产出最终答案 $\hat{y}$。

### 2.1.2 传统固定拓扑与可学习拓扑范式对比

依据拓扑构造自由度与推理期成本特征，现有多智能体通信架构可分为三类典型范式：
1. **静态预设拓扑**（如 `Chain`、`Star`、`Complete`、`LLM-Debate`）：节点数与连边模式在任务开始前人工写死，无需训练，但无法根据查询复杂度裁剪冗余通信，易造成高 Token 开销与噪声扩散；
2. **固定规模可学习图剪枝**（如 `GPTSwarm`、`AgentPrune`、`G-Designer` 及本文第三章 `SparoDAG`）：在预先给定的 $N$ 名专家候选池上学习条件边概率矩阵 $P \in [0, 1]^{N \times N}$，计算轻量、易于结合无环正则与物理跳过剪枝，但在开放异构任务中仍受限于预设人数 $N$；
3. **动态规模自回归拓扑生成**（如 `ARG-Designer` 及本文第四章 `OrthoDAG`）：从空图出发按自回归顺序联合预测“下一个招募的角色（或终止符 $\texttt{STOP}$）”与“该节点到历史前驱的有向连边”，天然满足拓扑无环并支持人数 $n \in [N_{\min}, N_{\max}]$ 自适应伸缩，更适配复杂度跨度极大的开放任务。

## 2.2 图神经网络与连续可微无环约束

### 2.2.1 动态图注意力网络（`GATv2`）与特征线性调制（`FiLM`）

传统图卷积网络（GCN）按固定归一化邻接权聚合邻居信息，而标准图注意力网络（GAT）的注意力权重排序不依赖于查询节点本身（静态注意力）。动态图注意力网络 `GATv2` 通过将非线性激活 $\mathrm{LeakyReLU}$ 置于线性变换之后，使任意一对节点 $(v_i, v_j)$ 的注意力打分随目标节点特征动态调整：
$$e_{ij} = \mathbf{a}^\top \mathrm{LeakyReLU}\!\left(W_s \mathbf{h}_i + W_d \mathbf{h}_j\right), \qquad \alpha_{ij} = \mathrm{softmax}_{j \in \mathcal{N}(i)}(e_{ij})$$
为将外部任务查询向量 $\mathbf{q}$ 细粒度注入图神经网络的中间隐状态，特征线性调制（Feature-wise Linear Modulation, `FiLM`）依据条件向量 $\mathbf{q}$ 生成逐通道缩放因子 $\boldsymbol{\gamma}(\mathbf{q})$ 与偏移因子 $\boldsymbol{\beta}(\mathbf{q})$：
$$\tilde{\mathbf{h}}_i = \big(\mathbf{1} + \boldsymbol{\gamma}(\mathbf{q})\big) \odot \mathbf{h}_i + \boldsymbol{\beta}(\mathbf{q})$$
当调制网络末层权重采用零初始化（Zero-Init）时，训练初期 $\boldsymbol{\gamma}(\mathbf{q}) = \mathbf{0}, \boldsymbol{\beta}(\mathbf{q}) = \mathbf{0}$，调制层退化为恒等映射，在极少样本在线强化学习场景下能显著抑制早期梯度震荡。

### 2.2.2 前向有向无环图编码与正交子空间投影

在自回归 DAG 生成的第 $i$ 步，已生成的前缀子图 $G_{<i}$ 既包含有向边拓扑结构，也定义了一组由已选专家嵌入张成的能力子空间 $\mathcal{S}_{<i} = \mathrm{span}(\mathbf{X}_{<i})$。一方面，双向有向图注意力（`BiDAG-Attn`）分别沿入边邻域 $\mathcal{N}^-(v)$ 与出边邻域 $\mathcal{N}^+(v)$ 聚合前驱与后继消息，能够同时捕捉前缀全局摘要与“尚未被下游消费的前沿节点”状态；另一方面，引入 Tikhonov 阻尼系数 $\eta > 0$ 的可微正交投影算子：
$$\mathbf{P}_{<i} = \mathbf{X}_{<i}^\top \!\left(\mathbf{X}_{<i}\mathbf{X}_{<i}^\top + \eta \mathbf{I}_{i-1}\right)^{-1}\!\mathbf{X}_{<i}, \qquad \mathbf{r}_{\text{uncov}}^{(i)} = (\mathbf{I} - \mathbf{P}_{<i})\mathbf{z}_0$$
可借助对称正定 Gram 矩阵的 Cholesky 分解高效求得任务向量 $\mathbf{z}_0$ 中与已有团队能力严格正交的未覆盖残差 $\mathbf{r}_{\text{uncov}}^{(i)}$，为“招募互补新角色”与“任务覆盖饱和时适时停止”提供显式几何判据。

### 2.2.3 连续可微无环图正则（`NOTEARS` 与 `DAGMA`）

将离散图无环约束转化为连续可微优化目标是因果发现与有向图学习的重要进展。经典的 `NOTEARS` 利用矩阵指数迹 $h_{\text{NOTEARS}}(W) = \mathrm{tr}(e^{W \odot W}) - N = 0$ 刻画无环性，但其存在数值溢出与小权重梯度消失问题。`DAGMA` 进一步提出基于 M-矩阵对数行列式的无环刻画：
$$h_{\text{DAGMA}}^{s}(W) = -\log\det\!\left(s I - W \odot W\right) + N \log s$$
当 $s I - W \odot W$ 位于 M-矩阵锥内部时，$h_{\text{DAGMA}}^{s}(W) \ge 0$ 且等号成立当且仅当 $W$ 对应的支撑图严格无环。相较 `NOTEARS`，`DAGMA` 梯度更平滑且计算复杂度仅为 $O(N^3)$；本文第三章将其迁移至多智能体软边概率矩阵 $P \in [0, 1]^{N \times N}$ 并证明取 $s = N$ 时全局无定义域崩溃风险。

## 2.3 策略优化与离线偏好对齐理论

### 2.3.1 策略梯度（`REINFORCE`）与组相对策略优化（`GRPO`）

在通信图采样与大语言模型协同推理中，由于外部 LLM 执行过程不可微，通常采用策略梯度估计图生成器参数 $\theta$ 的更新方向。经典单轨迹 `REINFORCE` 目标为 $\nabla_\theta J(\theta) = \mathbb{E}[\nabla_\theta \log \pi_\theta(G \mid Q) \cdot R(G, Q)]$，在样本量极少时梯度方差极大。组相对策略优化（Group Relative Policy Optimization, `GRPO`）针对同一输入查询 $Q$ 并行采样 $K$ 条轨迹 $\{G^{(1)}, \dots, G^{(K)}\}$，直接以组内标准化相对回报 $A_k = (R_k - \mu_R)/(\sigma_R + \epsilon)$ 作为优势估计，无需训练独立价值网络（Critic），非常契合少样本在线通信图优化。本文第三章在此基础上进一步将整图级优势细化至单边反事实条件优势。

### 2.3.2 直接偏好优化（`DPO`）与正样本防偏移保护（`DPOP` / `cDPO`）

当离线阶段已收集到同一查询 $Q$ 下的优劣拓扑偏好对 $(G^+, G^-)$ 时，直接偏好优化（Direct Preference Optimization, `DPO`）绕过显式奖励模型训练，直接利用策略与参考策略 $\pi_{\text{ref}}$ 的对数似然比构造隐式奖励差并最小化二元交叉熵：
$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(Q, G^+, G^-)}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(G^+ \mid Q)}{\pi_{\text{ref}}(G^+ \mid Q)} - \beta \log\frac{\pi_\theta(G^- \mid Q)}{\pi_{\text{ref}}(G^- \mid Q)}\right)\right]$$
在小样本偏好对齐中，标准 DPO 容易同时压低 $G^+$ 与 $G^-$ 的绝对似然以拉大相对差值，诱发正样本概率漂移。`DPOP` 通过在隐式奖励差中引入铰链惩罚 $\lambda_{\text{pop}} \mathrm{ReLU}(\log\pi_{\text{ref}}(G^+|Q) - \log\pi_\theta(G^+|Q))$ 守住正样本似然下界；保守标签平滑 `cDPO`（系数 $\epsilon$）则有效缓冲 LLM 评测偶发噪声。本文第四章将上述机制与节点–边均衡似然（$\alpha = 0.5$）结合，实现高效稳定的纯 CPU 离线图偏好对齐。

## 2.4 底座大语言模型与嵌入模型选型依据

### 2.4.1 生成式大语言模型选型与受控推理协议

为在可控实验预算下完成覆盖 5 大基准、十余组基线、全量消融、多随机种子复现及隐蔽对抗压测的严苛验证，同时检验算法向更强推理底座的迁移能力，本文采用“轻量主测底座 + 双异构强推理迁移底座”的分层选型策略（见 `表 2.1`）。全部实验均通过标准化 OpenAI 兼容接口调用，显式关闭思考链隐藏输出（`enable_thinking = false`，`ReasoningTokens = 0`），确保所有对比方法在完全一致的上下文窗口与采样口径下公平评测。

**表 2.1：生成式大语言模型选型与受控推理配置对比**

| 模型名称 | 所属角色 | 核心能力定位 | 受控推理参数配置 | 承担实验任务 |
| :--- | :--- | :--- | :--- | :--- |
| `qwen-flash` | 主实验统一底座 | 响应快、性价比高，适合大规模受控对比与全量消融 | `max_tokens=1000`（`AIME` 为 `10000`），`enable_thinking=false`，多智能体 `τ=1.0` | 全 5 域 996 题主对比、消融、3-Seed、扩展性、对抗与 `AIME` |
| `qwen-plus` | 强推理迁移底座 A | 同家族高阶推理与代码合成模型 | 与主实验一致，冻结拓扑生成器零重训 | 第三章、第四章 `HumanEval+` (124) 跨强底座验证 |
| `DeepSeek-V4.1-Flash` | 强推理迁移底座 B | 跨家族异构强代码与逻辑模型 | 与主实验一致，冻结拓扑生成器零重训 | 第三章、第四章 `MBPP+` (338) 跨强底座验证 |

### 2.4.2 语义嵌入模型选型分析

拓扑生成器需对每道输入查询与候选专家角色描述进行语义向量化。若依赖云端嵌入 API，不仅引入网络往返延迟与额外费用，也不利于端侧离线部署。因此，本文统一选用本地轻量级句向量模型 `sentence-transformers/all-MiniLM-L6-v2`（见 `表 2.2`），在纯 CPU 环境下即可实现毫秒级编码与零外部 API 开销，并同时集成至第五章 `TopoOpt-MAS` 平台中支撑角色池实时向量入库。

**表 2.2：语义嵌入模型选型对比**

| 候选模型 | 向量维度 | 参数规模 / 部署形态 | 单句 CPU 编码延迟 | 选型结论 |
| :--- | :---: | :---: | :---: | :--- |
| `all-MiniLM-L6-v2` | `384` | `22.7M` / 纯本地 CPU | `< 5 ms` | **本文采用**（极轻、零 API、英文/代码语义区分度优） |
| `bge-large-en-v1.5` | `1024` | `335M` / 推荐 GPU | `~45 ms` | 维度与 CPU 延迟偏高，易增加小样本图生成器过拟合风险 |
| 云端 Embedding API | `1536+` | 远程调用 / 计费 | `150–400 ms` | 存在网络抖动与额外费用，不利于离线复现 |

## 2.5 本章小结

本章从大语言模型多智能体时空通信图建模出发，系统梳理了本文所依赖的图神经网络与连续无环约束（`GATv2`、`FiLM`、`BiDAG-Attn`、正交子空间投影、`DAGMA`）、策略优化与离线偏好对齐理论（`GRPO`、`DPO`、`DPOP-cDPO`），并论证了受控大语言模型与本地轻量语义嵌入模型的选型依据，为第三章的固定规模在线剪枝、第四章的动态规模离线偏好生成与第五章的平台工程实现奠定了坚实的理论与技术基础。
