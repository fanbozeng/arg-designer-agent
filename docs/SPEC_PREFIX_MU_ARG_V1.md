# Prefix-MU-ARG 设计规格说明书（Frozen Spec v1.3）

> **文档用途**：面向顶会（NeurIPS / ICML / ICLR / ACL）的完整方法设计、数学形式化、受控消融协议与零 API 单元测试规格书（已合入三轮独立审查的全部 P1/P2 修正，具备零 API 实现与先导采集的双重冻结条件）。  
> **代码基线**：`魔改idea/arg-designer-agent`（分支 `exp/arg-designer-baseline`）  
> **实证依据**：`docs/BASELINE_ERROR_ANALYSIS.md` 与 `results/5domain_baseline/` 五域 996 题 Held-Out 及 507 份冷启动存档  
> **审稿红线声明**：  
> 1. 收敛到 **1 个可定义、可证伪的核心科学问题**，拒绝松散模块堆砌；  
> 2. 严禁将观测相关性包装为未经识别证明的因果/反事实；  
> 3. 严格隔离训练期监督信号与推理期可见状态，测试期零标签/零 Oracle 泄露。

---

## 一、底层本质诊断（基于源码与本地存档实测复核）

对 507 份冷启动存档（`results/5domain_baseline/*/cold_start/*.pt`）、已训练检查点 `best_model.pth` 及五域 996 题逐题日志的实测核验表明，原版 ARG-Designer 的失效由**（A）工程管线缺陷**与**（B）1D 序列正样本模仿范式的本质局限**共同引起：

### 1.1 已核验的源码级工程缺陷（必须先独立修平，不得计入算法创新收益）
1. **稠密边在解码器中塌缩，导致 996/996 题输出均为 $E = N - 1$**：
   - 本地 507 份冷启动存档实际上包含完整稠密监督：`Chain-3 (2边)` 170 份、`Star-4 (3边)` 169 份、`FullConnected-5 (10边)` 168 份，所有边均经 `graph.py:253` (`check_cycle`) 保证 $u < v$。
   - 稠密边在推理期消失源于两处源码缺陷：（i）`process_dataset.py:17,38` 硬设 `max_prev_node = 3`，截断 5 节点图中跨度为 4 的边 $(0 \to 4)$；（ii）`model.py:486-528` 逆序打包导致已训检查点 `output_edge` 在第 1 步将 **98.8%** 概率质量压到 `END_EDGE`（Channel 3），而 `sample()`（`model.py:584,703`）又错误采样 `HAS_EDGE_TOKEN = 1`（训练期实为 `NO_EDGE`，概率仅 **0.22%**），使约 99.8% 的节点行采出全 0，进而触发 `model.py:711-715` 强行补 1 条随机入边，最终呈现 $E = N - 1$。
2. **训练期任务文本字段错配（条件分布退化）**：
   - 507 份存档均存有 `task` 与 `y`，均无 `question`；但 `mmlu_adapter.py:98` 与 `humaneval_adapter.py:102` 读取 `getattr(pyg_graph, "question", "")`，导致训练期全部样本共享同一空串 `""` 常数向量。
3. **跨轮无记忆覆写（50% 工作节点开销静默丢弃）**：
   - `TestGraph._build_from_pyg`（`graph.py:473-508`）不建时间边（`temporal_predecessors == []`），`num_rounds=2` 时第 2 轮在 `node.py:159` 清空 `self.outputs = []` 后无记忆重跑，第 1 轮输出被完全覆盖。
4. **同题跨集切分泄露**：
   - `run_unified_5benchmarks.py:361-365` 将同题的多张候选图打散后按图切分 train/val，允许同一道题同时出现在训练集与验证集。

### 1.2 核心算法与图神经网络表征的三大本质缺陷
即便先修平上述 4 项工程缺陷，原版 **1D 扁平序列 GRU + 仅正样本加权 BCE 行为克隆（0.2 Node + 0.8 Edge）** 仍存在三项结构性瓶颈：

1. **拓扑前沿混叠（Frontier Aliasing）**：1D GRU 冻结已生成节点 $u$ 的历史隐状态 $\mathbf{h}_u$。当后续步 $t > u$ 决策连边 $u \to t$ 时，网络无法区分 $u$ 是**尚未被下游消费/核验的悬空前沿叶节点**（$\text{out-deg}=0$），还是**已被下游修改覆盖的过时草稿节点**（$\text{out-deg} \ge 1$）。
2. **语义覆盖混叠（Semantic Coverage Aliasing）**：单向量均值池化 $\mathbf{z}_0 \in \mathbb{R}^{384}$ 丢失题干多子句需求结构；若改用离散角色计数 $\mathbf{o}_{<t} \in \mathbb{N}_0^R$，又绑定了固定角色词表且无法识别近义角色的功能重叠。
3. **非单调边际协同失配与整图组均值反例**：
   - 多智能体协作的边际净效用关于团队规模是非单调的（简单题加节点零增益纯烧 Token，HotpotQA 甚至产生负迁移）。原版 `min_num_node >= 3` 与全零 `END_TOKEN` 禁止了 $N=1$ 单智能体直答；
   - 若简单改为**整图级组均值相对优势**，会出现反例：同题三图净效用为 `Solo=0.95`、`Solo+1=0.90`、`Bad5=0.10`，组均值 $0.65$ 会赋予净亏损 $-0.05$ 的 `Solo+1` 正梯度权重，违背“只在边际增效为正时扩展协作”的机制目标，且与 MaAS 等整图搜索工作定位重叠。

### 1.3 收敛后的唯一核心科学问题
> **核心科学问题**：在推理期仅可见题干 $x$ 与已构建前缀子图 $G_{<t}$ 的前提下，自回归有向图策略如何联合利用**前缀拓扑前沿状态**与**任务剩余语义覆盖几何**，通过**共享前缀上的停机 vs. 扩展边际效用优化**，在连续成本偏好 $\lambda$ 下学会何时早停（含 $N=1$ 直答）、如何选配互补角色以及如何建立有效汇合验证边？

---

## 二、核心方法设计：`Prefix-MU-ARG`（完整形式化定义）

设隐空间维度 $d = 256$，最大节点预算 $N_{\max} = 5$，候选角色集 $\mathcal{R} = \{1, \dots, R\}$。

### 2.1 严格同构不变的规范拓扑序与有序轨迹概率（修正三节点平局反例）
- **规范拓扑序（Exact Lexicographically Minimal Topological Order）**：因节点上限 $N_{\max} = 5$，任意合法 DAG 的合法拓扑排列数 $|\text{Topo}(G)| \le 5! = 120$。将离线 DAG 映射为有序构造轨迹 $\tau$ 时，遍历全部合法拓扑序 $\pi \in \text{Topo}(G)$，定义每个排列的唯一签名：
  $$\text{sig}(\pi) = \Big(\big(\text{role\_id}(\pi_0), \dots, \text{role\_id}(\pi_{N-1})\big),\; \text{upper\_tri\_bits}(G_\pi)\Big)$$
  取**字典序最小**的拓扑序 $\pi^* = \arg\min_{\pi \in \text{Topo}(G)} \text{sig}(\pi)$。
  - **同构不变性保证**：任何两个同构的角色标记 DAG 拥有完全相同的签名集合 $\{\text{sig}(\pi)\}$，因而必然映射到**完全一致**的角色序列与上三角邻接矩阵（彻底消除“同角色双根 $A \to C$、$B$ 孤立时交换 $A, B$ 编号导致邻接矩阵变化”的反例），且完全不依赖原始 `orig_id`。
- **有序轨迹与精确对数似然**：记轨迹 $\tau = \big(r_0, (r_1, \mathbf{m}_1), \dots, (r_{N-1}, \mathbf{m}_{N-1}), \text{STOP}\big)$（$N \in \{1, \dots, N_{\max}\}$），第 $t$ 步可行节点动作集 $\mathcal{A}_0^{\text{node}} = \mathcal{R}$（空根禁止 `STOP`）、$\mathcal{A}_t^{\text{node}} = \mathcal{R} \cup \{\text{STOP}\}$（$1 \le t < N_{\max}$）、$\mathcal{A}_{N_{\max}}^{\text{node}} = \{\text{STOP}\}$；若 $t \ge 1$ 且选角色 $r_t$，则入边掩码 $\mathbf{m}_t \in \{0,1\}^t$（至多 $2^4 = 16$ 种掩码）覆盖全部前序节点 $\{0,\dots,t-1\}$（彻底移除 `max_prev_node=3` 截断与事后删环补边）。精确**轨迹对数概率**为：
  $$\log \pi_\theta(\tau \mid x, \lambda) = \log \pi_\theta^{\text{node}}(r_0 \mid s_0, \lambda) + \sum_{t=1}^{N-1}\Big[\log \pi_\theta^{\text{node}}(r_t \mid s_t, \lambda) + \log p_\theta^{\text{mask}}(\mathbf{m}_t \mid s_t, r_t, \lambda)\Big] + \mathbb{I}[N < N_{\max}]\log \pi_\theta^{\text{node}}(\text{STOP} \mid s_N, \lambda)$$

---

### 2.2 输入编码与预算条件调制（$\lambda$-AdaLN-Zero）
1. **词元级任务语义矩阵**：提取冻结句向量编码器（`all-MiniLM-L6-v2`，$d_0=384$）池化前的词元隐状态 $\mathbf{H}_{\text{tok}}(x) \in \mathbb{R}^{L_x \times d_0}$ 与掩码 $\mathbf{m}_x \in \{0,1\}^{L_x}$，投影得：
   $$\mathbf{Z}_{\text{tok}} = \text{LN}(\mathbf{H}_{\text{tok}}(x)\mathbf{W}_{\text{tok}}) \in \mathbb{R}^{L_x \times d}, \qquad \mathbf{z}_0 = \frac{\sum_{\ell=1}^{L_x} m_{x,\ell}\mathbf{Z}_{\text{tok},\ell}}{\sum_{\ell=1}^{L_x} m_{x,\ell}} \in \mathbb{R}^d$$
2. **开放词表归一化角色嵌入**：对每个角色 $r \in \mathcal{R}$，由角色描述嵌入经投影后做 $\ell_2$ 单位球面归一化：$\mathbf{e}_r = \frac{f_\theta^{\text{role}}(\phi_{\text{role}}(r))}{\|f_\theta^{\text{role}}(\phi_{\text{role}}(r))\|_2 + \epsilon} \in \mathbb{S}^{d-1} \subset \mathbb{R}^d$；另设独立可学习终止嵌入 $\mathbf{e}_{\text{STOP}} \in \mathbb{R}^d$。
3. **$\lambda$-AdaLN-Zero 调制**：对 $\lambda \in [0, \lambda_{\max}]$，令 $\mathbf{c}_\lambda = \text{MLP}_\theta^\lambda\big(\text{Sinusoidal}(\log(1 + \lambda/\lambda_0))\big) \in \mathbb{R}^d$（$\lambda_0=0.05$），定义零初始化自适应层归一化：
   $$\text{AdaLN}(\mathbf{x}, \mathbf{c}_\lambda) = (\mathbf{1}_d + \mathbf{W}_\alpha \mathbf{c}_\lambda) \odot \text{LN}(\mathbf{x}) + \mathbf{W}_\beta \mathbf{c}_\lambda \in \mathbb{R}^{\dots \times d}$$
   *(去掉该模块将无法单模型连续调节成本-精度权衡；在消融中将与固定 $\lambda$ 独立模型组严格对照。)*

---

### 2.3 动态局部图编码器：前沿感知双向有向图网络（`F-DAGNN`）
在第 $t \ge 1$ 步前缀 DAG $G_{<t} = (V_{<t}, E_{<t})$ 上（$t=0$ 时 $\bar{\mathbf{g}}_0 = \bar{\mathbf{f}}_0 = \mathbf{0}_d$）：
- 对每个已生成节点 $u \in \{0, \dots, t-1\}$ 实时计算拓扑结构坐标：入度 $d_u^{\text{in}}$、出度 $d_u^{\text{out}}$、最长入径深度 $\ell_u$ 以及**悬空前沿标志** $\zeta_u^{(t)} = \mathbb{I}[d_u^{\text{out}} = 0] \in \{0, 1\}$。
- 初始层节点表征：$\mathbf{h}_u^{(t,0)} = \text{AdaLN}\big(\mathbf{e}_{r_u} + \mathbf{E}_{\text{in}}[d_u^{\text{in}}] + \mathbf{E}_{\text{out}}[d_u^{\text{out}}] + \mathbf{E}_{\text{dep}}[\ell_u] + \zeta_u^{(t)}\mathbf{w}_{\text{front}},\; \mathbf{c}_\lambda\big) \in \mathbb{R}^d$。
- 执行 $L = 2$ 层**正向推理流（$k \to u$）+ 反向消费核验流（$v \to u$）**双向注意力消息传递：
  $$\mathbf{m}_{u,\text{fwd}}^{(t,l)} = \sum_{k \in \mathcal{N}_{\text{in}}(u)} \alpha_{k\to u}^{(t,l)}\mathbf{W}_{\text{fwd}}^{(l)}\mathbf{h}_k^{(t,l)}, \qquad \mathbf{m}_{u,\text{rev}}^{(t,l)} = \sum_{v \in \mathcal{N}_{\text{out}}(u)} \beta_{u\leftarrow v}^{(t,l)}\mathbf{W}_{\text{rev}}^{(l)}\mathbf{h}_v^{(t,l)}$$
  $$\mathbf{h}_u^{(t,l+1)} = \mathbf{h}_u^{(t,l)} + \text{FFN}^{(l)}\Big(\text{AdaLN}\big(\mathbf{h}_u^{(t,l)} + \mathbf{m}_{u,\text{fwd}}^{(t,l)} + \mathbf{m}_{u,\text{rev}}^{(t,l)},\; \mathbf{c}_\lambda\big)\Big) \in \mathbb{R}^d$$
- 输出动态节点状态 $\tilde{\mathbf{h}}_u^{(t)} = \mathbf{h}_u^{(t,L)} \in \mathbb{R}^d$ 与双池化摘要：
  $$\bar{\mathbf{g}}_t = \frac{1}{t}\sum_{u=0}^{t-1}\tilde{\mathbf{h}}_u^{(t)} \in \mathbb{R}^d, \qquad \bar{\mathbf{f}}_t = \frac{\sum_{u=0}^{t-1}\zeta_u^{(t)}\tilde{\mathbf{h}}_u^{(t)}}{\sum_{u=0}^{t-1}\zeta_u^{(t)}} \in \mathbb{R}^d$$
- **可证伪必要性**：去掉 `F-DAGNN` 反向核验流与 $\zeta_u^{(t)}$ 将退回冻结节点状态的拓扑前沿混叠，新节点无法区分悬空待核验分支与已被消费的旧草稿。

---

### 2.4 任务-子图语义正交覆盖残差（`OrthoCov`，已修正高维稀释与奇异值上界）
记全角色嵌入矩阵 $\mathbf{E}_{\mathcal{R}} \in \mathbb{R}^{R \times d}$，已选前缀角色矩阵 $\mathbf{E}_{<t} = [\mathbf{e}_{r_0}, \dots, \mathbf{e}_{r_{t-1}}]^\top \in \mathbb{R}^{t \times d}$。构造阻尼 Tikhonov 投影算子（$\eta = 10^{-3} > 0$，Cholesky $C^\infty$ 光滑可微，秩亏安全）：

$$
\mathbf{P}_{\mathcal{R}} = \mathbf{E}_{\mathcal{R}}^\top \big(\mathbf{E}_{\mathcal{R}}\mathbf{E}_{\mathcal{R}}^\top + \eta\mathbf{I}_R\big)^{-1}\mathbf{E}_{\mathcal{R}} \in \mathbb{R}^{d \times d}, \qquad \mathbf{P}_{<t} = \mathbf{E}_{<t}^\top \big(\mathbf{E}_{<t}\mathbf{E}_{<t}^\top + \eta\mathbf{I}_t\big)^{-1}\mathbf{E}_{<t} \in \mathbb{R}^{d \times d}
$$

- **精确谱残差上界（严格修正）**：由 SVD 分解 $\mathbf{E}_{<t} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，对任意已选角色 $\mathbf{e}_r \in V_{<t}$，其正交补残差范数严格满足：
  $$\big\|(\mathbf{I}_d - \mathbf{P}_{<t})\mathbf{e}_r\big\|_2 \le \max_{\sigma \ge 0}\frac{\eta\sigma}{\sigma^2 + \eta} = \frac{\sqrt{\eta}}{2}$$
  （仅当 $t=1$ 或已选角色两两严格正交时进一步收紧至 $\frac{\eta}{1+\eta}$；当存在近共线近义角色时，上界仍由 $\frac{\sqrt{\eta}}{2} \approx 0.0158$ 严格控制，从连续几何上抑制同质角色重复堆叠）。
- **全角色技能子空间内的未覆盖能量比（消除 $R \ll d$ 高维稀释，且严格保界 $[0, 1]$）**：
  先将 $\mathbf{z}_0$ 投影至全角色技能子空间 $\mathbf{z}_{\mathcal{R}} = \mathbf{P}_{\mathcal{R}}\mathbf{z}_0 \in \mathbb{R}^d$，再计算前缀尚未覆盖的级联残差比（$t=0$ 时 $\delta_0 = 1$）：
  $$\delta_t = \frac{\big\|(\mathbf{I}_d - \mathbf{P}_{<t})\mathbf{z}_{\mathcal{R}}\big\|_2}{\|\mathbf{z}_{\mathcal{R}}\|_2 + \epsilon} \in (0, 1]$$
  *（说明：当 $\eta \to 0$ 时 $(\mathbf{I}_d - \mathbf{P}_{<t})\mathbf{P}_{\mathcal{R}} \equiv \mathbf{P}_{\mathcal{R}} - \mathbf{P}_{<t}$；采用级联形式而非直接差阵，可确保在 $\eta > 0$ 且出现重复角色时 $\|\mathbf{I}_d - \mathbf{P}_{<t}\|_2 \le 1$ 恒成立，绝不出现 $> 1$ 的数值越界。）*
- **词元级残差交叉注意力**：
  $$\mathbf{Z}_{\text{rem}}^{(t)} = \mathbf{Z}_{\text{tok}} - \big(\mathbf{Z}_{\text{tok}}\mathbf{P}_{<t}\big)\odot\sigma(\mathbf{w}_{\text{ret}}) \in \mathbb{R}^{L_x \times d}$$
  以 $\mathbf{q}_t = \text{AdaLN}(\mathbf{z}_0 + \bar{\mathbf{g}}_t + \bar{\mathbf{f}}_t, \mathbf{c}_\lambda) \in \mathbb{R}^d$ 对 $\mathbf{Z}_{\text{rem}}^{(t)}$ 做掩码交叉注意力，读出当前步剩余需求 $\mathbf{d}_{\text{rem}}^{(t)} \in \mathbb{R}^d$。

---

### 2.5 节点/停时与有向连边解码头 + 物理执行语义闭环
令综合决策隐状态 $\mathbf{u}_t^{\text{dec}} = \text{AdaLN}\big(\mathbf{W}_{\text{dec}}[\mathbf{q}_t \,\|\, \mathbf{d}_{\text{rem}}^{(t)}], \mathbf{c}_\lambda\big) \in \mathbb{R}^d$：
- **角色与停时 Logits**：
  $$\text{logit}_t(r) = \frac{\langle \mathbf{u}_t^{\text{dec}}, \mathbf{e}_r \rangle + \kappa \langle \mathbf{d}_{\text{rem}}^{(t)}, (\mathbf{I}_d - \mathbf{P}_{<t})\mathbf{e}_r \rangle}{\sqrt{d}}, \qquad \text{logit}_t(\text{STOP}) = \frac{\langle \mathbf{u}_t^{\text{dec}}, \mathbf{e}_{\text{STOP}} \rangle}{\sqrt{d}} + w_\delta(1 - \delta_t) + \mathbf{w}_{\text{stop},\lambda}^\top \mathbf{c}_\lambda + b_{\text{STOP}}$$
- **前沿感知联合入边掩码分类头（修正独立 Bernoulli 无法表达双峰互斥连边反例）**：
  当 $t \in \{1, 2, 3, 4\}$ 时，合法入边掩码总数至多 $2^t \le 16$。对每个候选角色 $r \in \mathcal{R}$ 及全部 $2^t$ 种掩码 $\mathbf{m} \in \{0, 1\}^t$，计算该掩码所选前驱节点的聚合特征 $\tilde{\mathbf{h}}_{\mathbf{m}}^{(t)} = \sum_{u=0}^{t-1} m_u \tilde{\mathbf{h}}_u^{(t)} \in \mathbb{R}^d$ 与入度基数嵌入 $\mathbf{E}_{\text{card}}[|\mathbf{m}|_1] \in \mathbb{R}^d$，直接预测 $2^t$ 类联合分类分布：
  $$\text{logit}_{\text{mask}}(\mathbf{m} \mid s_t, r, \lambda) = \mathbf{w}_{\text{mask}}^\top \text{GELU}\Big(\text{AdaLN}\big(\mathbf{W}_{\text{src}}\tilde{\mathbf{h}}_{\mathbf{m}}^{(t)} + \mathbf{E}_{\text{card}}[|\mathbf{m}|_1] + \mathbf{W}_{\text{dst}}\mathbf{e}_r + \mathbf{W}_{\text{ctx}}\mathbf{u}_t^{\text{dec}}, \mathbf{c}_\lambda\big)\Big) + b_{\text{mask}}$$
  $$p_\theta^{\text{mask}}(\mathbf{m} \mid s_t, r, \lambda) = \text{Softmax}_{\mathbf{m} \in \{0,1\}^t}\!\big(\text{logit}_{\text{mask}}(\mathbf{m} \mid s_t, r, \lambda)\big)$$
  - *（双峰反例验证：当目标分布为 `STOP=0.02, 10=0.49, 01=0.49` 时，联合掩码分类头可在给定容差内同时逼近 $p^{\text{mask}}(10) \approx 0.50$、$p^{\text{mask}}(01) \approx 0.50$ 且 $p^{\text{mask}}(00) + p^{\text{mask}}(11) < 0.05$，彻底消除独立 Bernoulli 阈值后误选从未评过的 `00` 的退化。）*
- **与 `F-DAGNN` 对齐的物理执行语义（统一应用于所有受控对比基线 $M_{1a} \sim M_6$）**：
  1. **$N = 1$（Solo Bypass）**：单次调用 $v_0$ 直接输出 $\hat{y}$，绕过 `decision_node`；
  2. **$N \ge 2$（单通拓扑执行 + 前沿叶节点汇报隔离）**：废除无记忆第 2 轮，单遍按拓扑序执行；`TestGraph.connect_decision_node()` **仅将终态悬空前沿叶节点（$\zeta_u^{(N)} = \mathbb{I}[d_u^{\text{out}} = 0] = 1$）连入 `decision_node`**，使已被下游核验覆盖的上游草稿被封装隔离，赋予 $\zeta_u^{(t)}$ 精确的物理执行语义。
  - *（明确执行语义边界：在 $t=1$ 处从 `STOP` 扩展到 $N=2$ 时，边际效用差包含“从直答切换至含汇聚器协作”的联合变化；$t \ge 2$ 则为同一前沿汇聚语义下的纯增量协作效用。）*
- **推理期联合动作精确贪心解码**：
  仅基于 $(x, \lambda)$ 逐步解码。在 $t=0$ 取 $r_0^* = \arg\max_{r \in \mathcal{R}} \pi_\theta^{\text{node}}(r \mid s_0, \lambda)$；在 $1 \le t < N_{\max}$ 直接在完整联合动作集 $\{\text{STOP}\} \cup (\mathcal{R} \times \{0,1\}^t)$（至多 $1 + 16R$ 项）上取全局最大：
  $$a_t^* = \arg\max_{a \in \{\text{STOP}\} \cup (\mathcal{R} \times \{0,1\}^t)} \pi_\theta(a \mid s_t, \lambda), \qquad \pi_\theta\big((r, \mathbf{m}) \mid s_t, \lambda\big) = \pi_\theta^{\text{node}}(r \mid s_t, \lambda) \cdot p_\theta^{\text{mask}}(\mathbf{m} \mid s_t, r, \lambda)$$
  当且仅当 `STOP` 概率不小于任何单个联合扩展动作 $(r, \mathbf{m})$ 的概率时立即停机。

---

### 2.6 离线前缀树采集协议、Bellman 估值与链式法则精确步级 KL

1. **离线共享前缀树 $\mathcal{T}_i$ 确定性采集与纳入规则（冻结候选生成、排序、去重与种子）**：
   在训练集 $\mathcal{D}_{\text{train}}$ 上按 `TaskId` 分组，固定随机种子，对每道训练题 $x_i$ 采用**确定性分层对称采集器**构建缓存树 $\mathcal{T}_i$：
   - **空根（$t=0$，$K_0 = 2$）**：对全角色池 $r \in \mathcal{R}$ 计算题干余弦相似度 $\cos(\phi(x_i), \phi_{\text{role}}(r))$（平局按 `role_id` 升序），固定选取前 $K_0 = 2$ 个初始角色并执行 $N=1$ Solo 缓存；
   - **中间层对称扩展（$K_1=2, K_2=2, K_3=1, K_4=1$）**：对每个待扩展前缀 $\tau_{<t}$，按固定分层规则生成去重后的候选动作 $(r_t, \mathbf{m}_t)$（优先从未实例化角色 $\mathcal{R}\setminus V_{<t}$ 中按余弦相似度降序、平局按 `role_id` 升序选角；若全员已实例化则按全池相似度选角）：
     - **支路 1（前沿全汇合）**：选第 1 顺位互补角色 $r_t^{(1)}$，掩码取**当前全部悬空前沿叶节点** $\mathbf{m}_t^{(1)} = (\zeta_0^{(t)}, \dots, \zeta_{t-1}^{(t)})$；
     - **支路 2（仅 $K_t=2$ 时，并行分支/链式精炼）**：选第 2 顺位互补角色 $r_t^{(2)}$；$t=1$ 时取**并行独立根掩码** $\mathbf{m}_1^{(2)} = (0)$（为 $t=2$ 构造双根汇合钻石创造前提），$t=2$ 时取**末节点链式掩码** $\mathbf{m}_2^{(2)} = (0, 1)$；
     - 所有扩展动作按 $(r_t, \mathbf{m}_t)$ 严格去重，并记录最终规范拓扑序下的唯一子前缀键；先导实验报告各深度候选覆盖率与 `EXPANDED` 前缀计数。
   - **节点状态显式标记与训练纳入条件**：每个缓存节点显式标记 `status` $\in \{\texttt{MAX\_NODES},\; \texttt{BUDGET\_UNEXPANDED},\; \texttt{EXPANDED}\}$。
     - **空根 $t=0$**：始终纳入训练，候选分支集为 $\mathcal{B}_i(\emptyset) = \mathcal{E}_i(\emptyset) \subseteq \mathcal{R}$（**不含 `STOP`**，绝不对零节点图打分）；
     - **非空前缀 $1 \le t < N_{\max}$**：**仅当 `status == EXPANDED`**（即实测了 `STOP` 且实测了至少 $1$ 个去重扩展动作 $|\mathcal{E}_i(\tau_{<t})| \ge 1$）时才纳入 Listwise 训练；`BUDGET_UNEXPANDED` 叶节点仅用于向上提供终端停机估值 $V_{\text{stop}}^\lambda$，**严禁**作为 `STOP=1` 训练样本。

2. **有限步前缀树自底向上最优 Bellman 估值（含空根 $t=0$ 监督与完整终局独立复跑验真）**：
   对任意动态采样的成本系数 $\lambda \sim p(\lambda)$，记非空前缀 $\tau_{<t}$ 立即停机效用为 $V_{\text{stop}}^\lambda(x_i, \tau_{<t}) = s(x_i, G(\tau_{<t})) - \lambda c(x_i, G(\tau_{<t}))$。对所有 $1 \le t \le N_{\max}$ 自底向上递推：
   $$V_\lambda^*(x_i, \tau_{<t}) = \begin{cases} V_{\text{stop}}^\lambda(x_i, \tau_{<t}), & \texttt{status} \in \{\texttt{MAX\_NODES}, \texttt{BUDGET\_UNEXPANDED}\} \\ \max\Big\{ V_{\text{stop}}^\lambda(x_i, \tau_{<t}),\; \max_{a_t \in \mathcal{E}_i(\tau_{<t})} V_\lambda^*(x_i, \tau_{<t} \oplus a_t) \Big\}, & \texttt{status} == \texttt{EXPANDED} \end{cases}$$
   同步回溯保存取得 $V_\lambda^*(x_i, \tau_{<t} \oplus a_t)$ 的**完整终局轨迹** $\tau^*(a_t)$。各层动作价值统一定义为：
   - **空根 $t=0$**：对每个候选首角色 $r_0 \in \mathcal{B}_i(\emptyset)$，$Q_\lambda^*(x_i, \emptyset, r_0) \triangleq V_\lambda^*\big(x_i, (r_0)\big)$（直接监督首角色选择随 $\lambda$ 适应！）；
   - **非空扩展前缀 $1 \le t < N_{\max}$**：对 $\mathcal{B}_i(\tau_{<t}) = \{\text{STOP}\} \cup \mathcal{E}_i(\tau_{<t})$，$Q_\lambda^*(x_i, \tau_{<t}, \text{STOP}) \triangleq V_{\text{stop}}^\lambda(x_i, \tau_{<t})$，$Q_\lambda^*(x_i, \tau_{<t}, a_t) \triangleq V_\lambda^*(x_i, \tau_{<t} \oplus a_t)$。
   - **胜者诅咒控制与固定双图独立复跑验真（Re-Execution Retention Check）**：
     1. 通过**对称子树宽度** + **低温执行**（统一 `T=0.2` 或 `T=0.0`）压缩偶然成功方差；
     2. 在先导集抽一批 `EXPANDED` 前缀，于第 1 批缓存中同步锁定**起始前缀图 $G(\tau_{<t})$** 与 **Bellman 最优动作对应的完整终局轨迹图 $G(\tau^*(a^*))$**（绝不在第 2 批重挑终局，也绝不只执行到一步节点）；第 2 批固定这两张图做独立执行，主报**配对净效用差** $\Delta U_\lambda^{(2)} = U_\lambda^{(2)}(G(\tau^*(a^*))) - U_\lambda^{(2)}(G(\tau_{<t}))$ 及其 95% 题目聚类 Bootstrap CI（仅当第 1 批平均优势显著偏离 $0$ 时附报优势保留率）。

3. **Warm-Start 阶段（全决策步数归一化 MLE）**：
   在每题效用最优轨迹 $\tau_i^*$ 上，按精确随机决策步数 $D(\tau_i^*) = 2N_i - 1 + \mathbb{I}[N_i < N_{\max}]$（$N_i$ 次节点分类 + $N_i-1$ 次联合掩码分类 + 停机分类）归一化负对数似然得到参考策略 $\pi_{\text{ref}}$。

4. **候选集内归一化前缀 Listwise 策略优化 + 联合分布链式法则精确步级 KL**：
   为避免未入选离线缓存的角色/动作在全空间分母中被无依据压低 logit，我们在**已实测候选分支集 $\mathcal{B}_i(\tau_{<t})$ 内做条件归一化（Plackett-Luce / Candidate-Restricted Softmax）**：
   $$\tilde{\pi}_\theta\big(a \mid s_{i,t}, \lambda;\; \mathcal{B}_i(\tau_{<t})\big) = \frac{\pi_\theta(a \mid s_{i,t}, \lambda)}{\sum_{a' \in \mathcal{B}_i(\tau_{<t})} \pi_\theta(a' \mid s_{i,t}, \lambda)}, \qquad a \in \mathcal{B}_i(\tau_{<t})$$
   目标权重由未做单题 $\sigma_i$ 缩放的 $Q_\lambda^*$ 给出：$w_\lambda(a \mid x_i, \tau_{<t}) = \text{Softmax}_{a \in \mathcal{B}_i(\tau_{<t})}\!\big(Q_\lambda^*(x_i, \tau_{<t}, a)/\tau_{\text{temp}}\big)$。总损失为候选集内前缀 Listwise 交叉熵与**全动作空间链式法则精确步级 KL**（锚定未评估动作不漂移）之和：
   $$\mathcal{L}_{\text{Prefix-MU}}(\theta) = \mathbb{E}_{x_i, \tau_{<t}, \lambda \sim p(\lambda)} \left[ -\sum_{a \in \mathcal{B}_i(\tau_{<t})} w_\lambda(a \mid x_i, \tau_{<t}) \log \tilde{\pi}_\theta\big(a \mid s_{i,t}, \lambda;\; \mathcal{B}_i(\tau_{<t})\big) + \beta \, D_{\text{KL}}^{\text{joint}}\big(\pi_\theta(\cdot \mid s_{i,t}, \lambda) \,\|\, \pi_{\text{ref}}(\cdot \mid s_{i,t}, \lambda)\big) \right]$$
   $$D_{\text{KL}}^{\text{joint}} = D_{\text{KL}}\Big(\pi_\theta^{\text{node}}(\cdot \mid s_{i,t}, \lambda) \,\Big\|\, \pi_{\text{ref}}^{\text{node}}(\cdot \mid s_{i,t}, \lambda)\Big) + \mathbb{I}[t \ge 1]\sum_{r \in \mathcal{R}} \pi_\theta^{\text{node}}(r \mid s_{i,t}, \lambda)\, D_{\text{KL}}\Big(p_\theta^{\text{mask}}(\cdot \mid s_{i,t}, r, \lambda) \,\Big\|\, p_{\text{ref}}^{\text{mask}}(\cdot \mid s_{i,t}, r, \lambda)\Big)$$

---

## 三、受控实验与单变量消融验证协议

### 3.1 数据隔离、同温锚点与统计推断卫生规范
1. **按 `TaskId` 分组切分**：训练集 40 题按 `TaskId` 严格切为 32 题训练 + 8 题开发验证（杜绝同题跨集泄露）；所有 $\lambda$、$C_{\text{ref}}$、$\tau_{\text{temp}}$ 仅在开发集确定。
2. **探索集与盲测确认集分离**：现有 996 题作为主基准对照集；最终确认性结论另在未参与方案挑选的新留出集（如 `GSM8K` / `MATH-500`）上验证。
3. **双单智能体锚点**：同时保留历史 `Vanilla (T=0)` 对照与**同温度、同提示规范的 `Solo-Matched` 锚点**（统一工作温度与官方评测脚本，确保代码域全部方法使用同一评测器，且严格满足 $\text{Acc}(M_k) - \text{Acc}(\text{Solo}) \equiv \text{PRR}_{\text{all}}(M_k) - \text{NTR}_{\text{all}}(M_k)$）。
4. **统计推断单位（Cluster-by-Task Bootstrap）**：运行 $S = 3$ 个训练种子（`42, 43, 44`），逐种子报告原始结果，并**以题目 $x$ 为唯一抽样单元**做 $B = 20,000$ 次配对 Bootstrap，直接针对**均值差（$\Delta\text{Score}$、$\Delta\bar{C}_{\text{tok}}$、$\Delta\bar{U}_\lambda$、$\Delta\text{PRR}_{\text{all}}$、$\Delta\text{NTR}_{\text{all}}$）**计算 95% 置信区间，跨五域做 Holm-Bonferroni 校正（FWER $\alpha = 0.05$）。

### 3.2 第一阶段：门控先导实验（`HotpotQA` + `MMLU-Pro`，先定机制胜负）
在全量跑五域前，用完全相同的执行器（统一叶节点汇聚 + 单通执行）与完全相同的缓存前缀树 $\mathcal{T}_i$（所有整图基线均将 $\mathcal{T}_i$ 中全部可停机前缀作为候选终局，保证 100% 同执行预算），跑通 **完整 $2\times 2$ 正交矩阵 + `B_Router` 强路由基线**（共 5 组），并同步报告各深度 `EXPANDED` 前缀数与**独立复跑优势保留率**：
1. **`B_Router`（二选一强路由基线）**：仅在 `Solo` 与开发集最优固定多人图间路由；检验自由构图是否超越简单分流。
2. **`O_WholeGraph_1DGRU`（$2\times 2$ 格 1）**：`1D-GRU + 离散计数` + **整图 Listwise**（补齐缺失的第 4 格）。
3. **`O_WholeGraph_FDAGNN`（$2\times 2$ 格 2）**：`F-DAGNN + OrthoCov` + **整图 Listwise**。
4. **`P_1DGRU`（$2\times 2$ 格 3）**：`1D-GRU + 离散计数` + **前缀 Bellman-Listwise**。
5. **`Prefix-MU-ARG`（$2\times 2$ 格 4，完整核心方法）**：`F-DAGNN + OrthoCov` + **前缀 Bellman-Listwise** + 两项机制探针（**题目嵌入置换探针**与**单边受控翻转干预**）。

### 3.3 第二阶段：完整单变量消融阶梯（$M_0 \sim M_6$ + $2\times 2$ 架构×目标正交格）

| 编号 | 变体 | 执行器与管线 | 图骨干与语义表征 | 训练目标与 $\lambda$ | 相对上一行的唯一单变量变化 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **$M_0$** | `ARG-Designer (Raw)` | 原版（含 Bug + 全节点汇聚 + 2 轮） | 1D-GRU，空串，$N \ge 3$ | 正样本未归一化 BCE | 原始历史基线 |
| **$M_{1a}$** | `ARG-Designer (Clean)` | **统一干净执行器**（修字段/边通道 + 单通 + **叶节点汇聚**） | 1D-GRU，真实 $\mathbf{z}_0$，$N \ge 3$ | 正样本决策步归一化 MLE | 剥离全部工程与执行器修复收益（后续全部变体执行器锁死与 $M_{1a}$ 一致） |
| **$M_{1b}$** | `+ Best-Traj MLE` | 同 $M_{1a}$ | 同 $M_{1a}$（$N \ge 3$，无计数） | **最优轨迹 MLE**（每题效用最高图） | **单变量剥离训练样本筛选收益**（锁定动作空间与输入不变） |
| **$M_{2a}$** | `+ SoloStop` | 同 $M_{1a}$ | 1D-GRU + $\mathbf{z}_0$ + **$N \in [1,5]$ + 可学习 $\mathbf{e}_{\text{STOP}}$** | 同 $M_{1b}$（最优轨迹 MLE） | **单变量验证开放 $N=1$ Solo/STOP 早停净收益**（不混入角色计数） |
| **$M_{2b}$** | `+ RoleCount` | 同 $M_{1a}$ | 1D-GRU + $\mathbf{z}_0$ + $N \in [1,5]$ + **离散计数 $\mathbf{o}_{<t}$** | 同 $M_{1b}$ | **单变量验证离散角色计数增益**（作为升级图架构前的强 1D-GRU 基线） |
| **$M_3$** | `+ F-DAGNN` | 同 $M_{1a}$ | **F-DAGNN** + $\mathbf{z}_0$ + $\mathbf{o}_{<t}$ | 同 $M_{1b}$ | **单变量验证 F-DAGNN 动态有向图编码** |
| **$M_4$** | `+ OrthoCov` | 同 $M_{1a}$ | F-DAGNN + **词元 $\mathbf{Z}_{\text{tok}}$ + Tikhonov 正交残差**（去 $\mathbf{o}_{<t}$） | 同 $M_{1b}$ | **单变量验证 OrthoCov 语义覆盖几何** |
| **$M_5$** | `+ Prefix-Bellman-Listwise` (固定 $\lambda$) | 同 $M_{1a}$ | F-DAGNN + OrthoCov | **离线前缀树 Bellman Listwise + 链式法则 KL**（固定 $\lambda_0$） | **单变量验证共享前缀边际效用目标**（同时配 `O_WholeGraph` 与 `P_1DGRU` 构成正交对照） |
| **$M_6$** | **`Prefix-MU-ARG (Full)`** | 同 $M_{1a}$ | F-DAGNN + OrthoCov + **$\lambda$-AdaLN** | **多 $\lambda \sim p(\lambda)$ 摊销训练** | **单变量验证单模型连续帕累托可控性**（对比 5 个独立 $M_5(\lambda)$ 的超体积 HV） |

### 3.4 固定分母图结构与语义诊断指标
全部指标以域测试集总数 $n_d$ 为固定分母：主得分（Acc / EM / F1 / Pass@1）、$\bar{C}_{\text{tok}}$、$\bar{U}_{\lambda_0}$、$\text{PRR}_{\text{all}}$、$\text{NTR}_{\text{all}}$、`Solo` 率；以及精确拓扑形态指标（均作为描述性形态探针，不预设单向越高越好）：
- **多父汇合率 `MPR`**：$\frac{1}{n_d}\sum \mathbb{I}[\max_v d_v^{\text{in}} \ge 2]$；
- **无向圈秩率 `UCR`**：$\frac{1}{n_d}\sum \mathbb{I}[|E| - |V| + c_{\text{wcc}}(G) \ge 1]$；
- **弱连通分量均值 `WCC`**、**前沿收敛比 `FCR`**、**角色语义体积 $\text{Vol}_{\text{sem}} = \frac{1}{|V|}\log\det(\mathbf{E}_V\mathbf{E}_V^\top + \eta\mathbf{I})$**。

---

## 四、零 API 成本前置单元测试清单（实现后必须 100% 通过方可调 LLM）

在花费任何 1 个 LLM API Token 之前，必须在 `tests/test_prefix_mu_arg.py` 中通过以下 **10 项纯本地确定性单元测试**：

1. **`test_canonical_topo_order_invariance`**：显式构造三节点反例（同角色双根 $A \to C$、$B$ 孤立，交换 $A, B$ 编号）以及 20 次随机重编号的 5 节点 DAG，验证字典序最小拓扑序输出 **bit-for-bit 完全一致** 的角色序列与上三角邻接矩阵，且所有边满足 $u < v$。
2. **`test_orthocov_bounds_and_rank_deficiency`**：构造 $d=256, R=6$ 含完全重复角色（`5×Bug Fixer`）与近共线角色（$\theta \in [10^{-5}, 1]$）的极端测试，验证（a）Cholesky 求解无 NaN/Inf 且梯度有限；（b）$\|(\mathbf{I}_d - \mathbf{P}_{<t})\mathbf{e}_r\|_2 \le \frac{\sqrt{\eta}}{2}$ 严格成立；（c）级联 $\delta_t \in [0, 1]$ 严格不越界且加入新正交角色时单调不增。
3. **`test_fdagnn_reverse_message_isolation`**：构造两张拓扑结构坐标（$d_1^{\text{in}}, d_1^{\text{out}}=1, \ell_1, \zeta_1=0$）完全相同、仅下游消费者 $v_2$ 角色不同的图（$v_1 \to v_2(\text{Critic})$ vs. $v_1 \to v_2(\text{Mathematician})$），验证开启反向消息通道 $\mathbf{m}_{\text{rev}}$ 时 $\|\tilde{\mathbf{h}}_1^{(3)}(A) - \tilde{\mathbf{h}}_1^{(3)}(B)\|_2 > 0$，关闭 $\mathbf{m}_{\text{rev}}$ 时严格为 `0.0`，精准隔离反向消费流作用。
4. **`test_bimodal_mask_and_joint_greedy_decode`**：（a）随机采样 50 条轨迹验证 `sample()` 与 `log_prob(tau)` 绝对误差 $< 10^{-5}$；（b）注入双峰互斥连边反例（两前驱、单角色，目标 `STOP=0.02, 10=0.49, 01=0.49`），验证联合掩码分类头训练收敛后**同时满足** `|p(10) - 0.50| < 0.05`、` |p(01) - 0.50| < 0.05` 且 `p(00) + p(11) < 0.05`（杜绝只学会单峰 `p(10)=0.99` 蒙混过关），且解码选中 `10` 或 `01`；（c）注入 `STOP=0.40, (r,10)=0.31, (r,01)=0.29` 反例，验证联合动作贪心解码正确输出 `STOP`。
5. **`test_zero_init_adaln_identity`**：验证初始化时刻对任意不同 $\lambda_1 \neq \lambda_2$，$\text{AdaLN}(\mathbf{x}, \mathbf{c}_{\lambda_1}) \equiv \text{AdaLN}(\mathbf{x}, \mathbf{c}_{\lambda_2}) \equiv \text{LayerNorm}(\mathbf{x})$（误差 $< 10^{-6}$），确保 Warm-Start 稳定。
6. **`test_chain_rule_joint_kl_exact_enum`**：在 2 角色、2 前驱小例子（共 $1 + 2 \times 2^2 = 9$ 个完整联合动作：`STOP` + 8 种扩展）上，显式枚举全部 9 项联合概率计算暴力 KL，验证与链式法则闭式公式 $D_{\text{KL}}^{\text{joint}}$ 绝对误差 $< 10^{-6}$，且 $\theta=\theta_{\text{ref}}$ 时严格为 `0.0`。
7. **`test_prefix_bellman_backup_and_root_switch`**：（a）在延迟获益反例（`0.95 -> 0.90 -> 1.00`）与劣化反例（`0.95 -> 0.90 -> 0.10`）上验证自底向上 Bellman 估值分别给出 `1.00 > 0.95` 与 `0.90 < 0.95`，且 `BUDGET_UNEXPANDED` 叶节点不被纳入 `STOP=1` 训练样本；（b）构造空根 $t=0$ 合成双角色测试（角色 A 廉价 `Solo=0.90, c=0.2`；角色 B 昂贵但加验证可达 `1.00, c=1.0`），验证不同 $\lambda$ 下空根 $Q_\lambda^*(x,\emptyset,r_0)$ 精确互换最优首角色，且收敛后 $\lambda$-AdaLN 条件模型能按 $\lambda$ 正确切换首角色。
8. **`test_frontier_leaf_decision_wiring`**：使用 Mock LLM 构造 3 种图（$N=1$、线性链 $0\to 1\to 2$、双分支 $0\to 2, 1$），验证：（a）$N=1$ 时 `decision_node` 调用次数为 **0**；（b）线性链时仅节点 `2` 连入 `decision_node`；（c）双分支时仅叶节点 `{1, 2}` 连入 `decision_node`，节点 `0` 被封装隔离。
9. **`test_task_id_grouped_split_zero_leakage`**：构造每题 4 张候选图的 40 题模拟数据集，验证按 `TaskId` 分组切分后 `set(train_task_ids) & set(val_task_ids) == set()`。
10. **`test_no_inference_leakage_static_check`**：验证推理接口 `greedy_decode(task_text, lam)` 的签名与前向图中不接收 `gold`、`reward`、`is_correct`、`tokens` 等任何训练期监督字段。
