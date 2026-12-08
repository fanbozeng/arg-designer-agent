# 方案设计文档：基于结构感知图解码与代价感知偏好优化的自回归多智能体拓扑生成（`DAG-DPO-ARG`）

> **文档目标**：用“大白话 + 严谨公式 + 精准代码接口”说清楚我们在 `ARG-Designer` 上到底改哪两部分、为什么能发 CCF-A、消融表怎么设计，以及如何严格控制 API 费用。

---

## 1. 一句话看懂我们要做什么

官方 `ARG-Designer`（以及原班人马 2026 年 3 月的升级版 `GoAgent`）都有两个最核心的底层硬伤：
1. **生成器是“瞎子”（一维 GRU 看不见图结构）**：它按顺序把已选角色塞进一维 GRU，**完全看不到已生成子图的连边拓扑**，也不知道已选角色是不是在“重复堆废话”；
2. **训练是“偏科生”（只学正样本、扔掉所有失败图）**：冷启动搜图后，它只留下“答对的图”做交叉熵模仿（Positive-Only MLE），把所有“答错/画蛇添足/导致错误级联的图”全扔了，结果一推理就狂加 4–5 个节点，越协作越错、越跑越贵。

我们的方案**不改提示词、不加 doctest、不搞工程补丁**，只做 **2 个纯神经网络与算法模块**（完全对齐 `GoAgent` 的干净论文结构）：
* **模块 1（网络架构创新）**：用 **双向结构感知图解码器（`F-DAGNN + OrthoCov`）** 替换原版一维 GRU，让生成器每一步都能直接“看见”当前子图的 DAG 拓扑结构与未覆盖语义残差；
* **模块 2（训练范式创新）**：用 **代价感知图偏好优化（`Cost-Aware Graph-DPO`）** 升级原版纯正样本 MLE，把冷启动搜出来的“错题图”和“臃肿长图”变成负样本 $G^-$，和“答对且精简的图” $G^+$ 组成偏好对，直接教生成器**“喜欢对且精简的图，排斥错或臃肿的图”**。

---

## 2. 为什么这个方向有足够大的涨分与省钱空间？（基于 `EXP-01` 实测证据）

在 5 域 996 题测试集（底座 `qwen-flash`，`seed=42`）上，官方 `ARG-Designer`（`EXP-01`）的真实痛点非常明显：

| 数据集 | 官方 `ARG-Designer` (`EXP-01`) | 平均节点 / 边 | 总 Token | 同底座精简 3 节点参考 | 暴露出的涨分/省钱空间 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `HotpotQA` | `61.18%` (EM `53.1%` / F1 `69.2%`) | `4.16` / `3.16` | `3.24M` | `~70%+` | **错误级联暴跌 `-9%`** |
| `MBPP+` | `79.29%` | `4.33` / `3.33` | `1.54M` | `~89%–91%` | **冗余节点改坏代码 `-10%`** |
| `MMLU-Pro` | `75.63%` | `3.98` / `2.98` | `2.68M` | `~80.6%` | **掉分 `-5%`** |
| `HumanEval+` | `89.52%` | `4.23` / `3.23` | `0.76M` | `~92.7%` | **掉分 `-3.2%`** |
| `AQuA` | `88.32%` | `3.71` / `2.71` | `2.59M` | `~88.8%` | 冗余节点烧 token |
| **5 域宏平均** | **`78.79%`** | **`4.08` / `3.08`** | **`10.81M`** | **`84.24%`** | **`+5%～+6%` 提分 + `60%～75%` 省钱** |

---

## 3. 与 `ARG-Designer`、`GoAgent` 的精准差异定位

| 对比维度 | `ARG-Designer` (基线) | `GoAgent` (arXiv:2603.19677) | **本方案 (`DAG-DPO-ARG`)** |
| :--- | :--- | :--- | :--- |
| **历史子图编码器** | 一维 GRU（无拓扑感知） | 一维 GRU（无拓扑感知，仅把节点换成静态群组） | **模块 1：`F-DAGNN + OrthoCov` 双向 DAG 编码器 + 正交语义残差** |
| **去冗余机制** | 无 | 条件信息瓶颈（CIB，隐空间 KL 压缩） | **显式正交子空间投影（OrthoCov）+ 代价惩罚负样本对比** |
| **训练目标** | 仅正样本 Teacher-Forcing MLE（丢弃所有失败图） | 仅正样本 MLE + KL（仍丢弃所有失败图） | **模块 2：`Cost-Aware Graph-DPO`（同时利用正样本图与失败/臃肿负样本图）** |
| **消融结构** | — | 4 行（Full / w/o Group / w/o CIB / w/o ALL） | **4 行（Full / w/o 模块 1 / w/o 模块 2 / w/o ALL）** |

---

## 4. 两大核心模块的详细设计（大白话 + 公式 + 代码改动点）

### 模块 1：结构感知前瞻图解码器（`F-DAGNN + OrthoCov`）

#### 它改在哪里？（精准对接原版代码）
在原版 [experiment/model.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/model.py) 的第 327 行与第 442–457 行，官方 `ARG-Designer` 聚合已生成节点的方式是：
```python
# 原版 ARG-Designer：把前 i 个节点的角色向量直接扔进 1D GRU，完全不管边！
_, h_agg = self.prev_nodes_aggregator(prev_embs.unsqueeze(0))
combined_emb = (1 - gate) * h_node + gate * t_emb
```
我们直接将 `self.prev_nodes_aggregator` 替换为**已经写好并通过单元测试的** [FDAGNNEncoder](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/prefix_mu_arg/model.py#L136-L188) + [OrthoCovModule](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/prefix_mu_arg/model.py#L191-L242)：

#### 数学原理（为什么比 1D GRU 强？）
在第 $t$ 步生成新节点之前，已有部分有向无环图 $G_{<t} = (V_{<t}, E_{<t})$：
1. **双向 DAG 消息传递（`F-DAGNN`）**：
   * 给每个已有节点注入拓扑坐标（入度、出度、深度、是否为悬空前沿节点 $f_u \in \{0, 1\}$）；
   * 做 $L=2$ 层**前向前提汇聚 + 反向验证回传**注意力消息传递，输出全局子图表示 $\bar{g}_{<t}$ 与前沿汇聚表示 $\bar{f}_{<t}$。
2. **正交语义覆盖残差（`OrthoCov`）**：
   * 设已选角色矩阵为 $E_{<t} \in \mathbb{R}^{t \times d}$，计算任务向量 $z_0$ 在已选角色子空间上的 Tikhonov 正则投影：
     $$P_{<t} = E_{<t}^\top \left(E_{<t} E_{<t}^\top + \eta I\right)^{-1} E_{<t}, \qquad r_{<t} = (I - P_{<t}) z_0$$
   * 残差能量比 $\delta_{<t} = \frac{\|r_{<t}\|_2}{\|z_0\|_2 + \epsilon} \in (0, 1]$ 直观刻画**“当前题目还有多少视角没被已有专家覆盖”**：
     * $\delta_{<t}$ 大 $\implies$ 还需要补充与现有角色正交的互补专家；
     * $\delta_{<t}$ 小 $\implies$ 任务视角已经覆盖充分，引导生成器尽早输出 `END` 停止。
3. **无痛融合回自回归主干**：
   * 将 $[\bar{g}_{<t} \,\|\, \bar{f}_{<t} \,\|\, r_{<t} \,\|\, \delta_{<t}]$ 投影回 `embedding_dim`，替代原版 `h_node` 参与门控融合与 `node_gru` 预测。

---

### 模块 2：代价感知图偏好优化（`Cost-Aware Graph-DPO`）

#### 它改在哪里？（精准对接原版代码）
在原版 [experiment/train_ARGDesigner.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/train_ARGDesigner.py) 的第 48–49 行：
```python
# 原版 ARG-Designer：已经算出了每个图的精确自回归对数似然 log_ll = log π_θ(G | Q)
log_ll, batch_role_accuracy = model(graphs, task_embedding)
loss = -torch.mean(log_ll)  # 但只对正样本做 MLE，完全不管负样本！
```
`ARGDesigner.forward()` **天然就返回了整张图的精确自回归对数概率** $\log \pi_\theta(G \mid Q)$，接入 Graph-DPO 极其干净！

#### 怎么构造偏好对 $(G^+, G^-)$？（零额外搜索浪费）
在冷启动阶段对每道训练题 $Q$ 试跑候选图（涵盖 1 节点、2 节点、3 节点、4 节点及不同拓扑）时，**不再扔掉失败图和臃肿图**，而是给每个试跑过的图 $G$ 计算**代价感知效用**：
$$U_\lambda(G \mid Q) = \text{Score}(G, Q) - \lambda \cdot \frac{\text{Tokens}(G, Q)}{C_{\text{ref}}}$$
对同一道题 $Q$，只要两个候选图满足 $U_\lambda(G^+) - U_\lambda(G^-) \ge \tau_{\min}$，就自动组成一条偏好对 $(Q, G^+, G^-)$，自然覆盖两类关键对比：
1. **防错误级联对（Correctness Contrast）**：$G^+$ 答对、$G^-$ 答错（比如 4 节点冗余链把原本对的答案改错）$\implies$ 教生成器**避开容易引发幻觉放大和错误级联的拓扑**；
2. **防过度扩张对（Parsimony Contrast）**：$G^+$ 答对且只有 1–2 个节点、$G^-$ 虽然也答对但堆了 4–5 个节点 $\implies$ 教生成器**能用 1–2 个节点解决就果断输出 `END`，绝不瞎烧 token**。

#### 数学损失函数
先用冷启动正样本图做少量 epoch 的 SFT 预热得到冻结参考策略 $\pi_{\text{ref}}$，再用联合损失微调 $\pi_\theta$：
$$\Delta_\theta(G^+, G^-; Q) = \beta \Big[ \big(\log \pi_\theta(G^+ \mid Q) - \log \pi_{\text{ref}}(G^+ \mid Q)\big) - \big(\log \pi_\theta(G^- \mid Q) - \log \pi_{\text{ref}}(G^- \mid Q)\big) \Big]$$
$$\mathcal{L}_{\text{Cost-DPO}} = -\mathbb{E}_{(Q, G^+, G^-)} \Big[ w(G^+, G^-) \cdot \log \sigma\big(\Delta_\theta(G^+, G^-; Q)\big) \Big]$$
其中偏好权重 $w(G^+, G^-) = \text{clip}\big(U_\lambda(G^+) - U_\lambda(G^-),\, 0.1,\, 1.5\big)$ 让“效用差距越大”的对比样本拥有越强梯度。最终总损失为：
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MLE}}(G^+) + \alpha \cdot \mathcal{L}_{\text{Cost-DPO}}(G^+, G^-)$$
（保留 $\mathcal{L}_{\text{MLE}}(G^+)$ 是为了防止小样本下 DPO 发生对数概率整体塌缩，业界公认的 DPO + NLL 稳健写法。）

---

## 5. 论文消融实验设计（完全对齐 `GoAgent` 的 4 行标准）

所有变体使用**完全相同的底座模型、完全相同的角色池、完全相同的冷启动训练题与测试集**，仅开关两个核心模块：

| 编号 | 消融变体名称 | 模块 1 (`F-DAGNN + OrthoCov`) | 模块 2 (`Cost-Aware Graph-DPO`) | 对应验证的科学问题 |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **`DAG-DPO-ARG` (Full)** | ✅ | ✅ | 完整方案（目标：准确率最高 + Token 最省） |
| 2 | **`w/o StructDec` (退回 1D GRU)** | ❌ | ✅ | 单独验证**模块 1**（结构感知图解码器 vs 1D GRU） |
| 3 | **`w/o Graph-DPO` (退回正样本 MLE)** | ✅ | ❌ | 单独验证**模块 2**（正负偏好对比 vs 纯正样本模仿） |
| 4 | **`w/o ALL` (官方 `ARG-Designer`)** | ❌ | ❌ | 基线对照（**5 域 996 题已在 `EXP-01` 跑完，无需重跑**） |

**额外加分实验（论文亮点，均可在核心消融通过后再做）**：
* **$\lambda$ 帕累托曲线**：扫描 $\lambda \in \{0.0, 0.05, 0.10, 0.20\}$，展示不同预算偏好下的准确率-Token 权衡曲线；
* **恶意节点/提示词注入鲁棒性**（对标 `GoAgent` Fig. 4）：验证 `Graph-DPO` 生成的精简高信噪比图比 `ARG-Designer` 冗余长图更抗污染。

---

## 6. 严格防烧钱的执行路线图（先小试、后放大）

> **铁律**：每一步需要调云端 API 之前，**必须先报出精确 API 调用次数与预估人民币费用**，得到你的明确批准再启动。

| 阶段 | 具体工作 | 是否调用 API | 验收标准（Go / No-Go 门控） |
| :--- | :--- | :---: | :--- |
| **阶段 0：代码改造与单测** | 1. 在 `experiment/model.py` 中接入模块 1 开关（`use_struct_dec`）；<br>2. 新增 `experiment/train_dag_dpo.py` 实现模块 2 开关（`use_graph_dpo`）；<br>3. 写单元测试验证梯度、维度、4 组消融开关无 Bug。 | **0 次（0 元）** | 单元测试全绿，前向/反向传播无报错 |
| **阶段 1：单域极小 Pilot** | 选官方 `ARG-Designer` 掉分最狠的 **1 个域**（推荐 `MBPP+` 或 `HotpotQA`）：<br>- 仅 **25–30 道训练题** 收集正/负候选图（1–4 节点）；<br>- 在本地训练全部 3 个新变体（Full / w/o M1 / w/o M2）；<br>- 在 **50–60 道测试题** 上评测 4 行消融。 | **预计极小量**<br>（跑前报精确预算，经你批准再跑） | **硬门槛**：`Full` 相比官方 `ARG-Designer` 准确率 **至少 +3% 且省 Token ≥ 30%**，同时 `Full > w/o M1` 且 `Full > w/o M2` |
| **阶段 2：全量 5 域评测** | **只有阶段 1 过关**，才扩展到完整 5 域 996 题测试集 + 帕累托曲线 + 论文图表整理。 | 跑前再次报精确预算，经你批准再跑 | 产出一套可直接放进 CCF-A 论文的主表、4 行消融表与帕累托图 |

---

## 7. 下一步等你确认

请先过目这份方案文档：
1. 你觉得这两个模块（**模块 1 `F-DAGNN + OrthoCov` 结构感知解码器** + **模块 2 `Cost-Aware Graph-DPO` 偏好优化**）讲得够不够清楚、论文够不够硬核？
2. 如果你认可，我就先开始 **阶段 0（完全 0 API 费用）**：把这两个模块和 4 组消融开关干净地接入代码，写好单元测试；然后再给你算清楚 **阶段 1 单域 Pilot** 的精确 API 次数和人民币花费，等你拍板再跑。
