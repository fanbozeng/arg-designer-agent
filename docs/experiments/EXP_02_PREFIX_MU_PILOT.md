# EXP-02：Prefix-MU-ARG 双域门控先导实验对齐文档

> **状态**：待用户确认（确认后开发采集/训练脚本并开跑）  
> **创建时间**：2026-12-06  
> **所属分支**：`exp/prefix-mu-arg`（基线提交 `91aa3d4`，10/10 零 API 单测已全绿）  
> **规格依据**：`docs/SPEC_PREFIX_MU_ARG_V1.md`（Frozen Spec v1.3）  
> **核心目标**：在投入全量五域（996 题 × 3 种子）之前，先在负迁移重灾区 **`HotpotQA`** 与复杂综合推理区 **`MMLU-Pro`** 上完成**固定终局双图独立复跑验真**与**完整 $2\times 2$ + 强路由门控对照**，以最小 API 成本检验共享前缀 Bellman 监督与 `F-DAGNN + OrthoCov` 架构的真实净收益。

---

## 1. 数据集与严格防泄露切分口径

两个先导域均使用与 `EXP-01` 完全相同的数据文件，但修正原仓库按图打散切分的泄露问题，**严格按 `TaskId` 分组切分**：

| 域 | 数据来源 | 训练题（`train`） | 开发选型题（`val`） | Held-Out 测试题（`test`） | 主评分指标 $s(x, G)$ |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`hotpotqa`** | `GDesigner/datasets/new_benchmarks/hotpotqa_200.jsonl` | 32 题 | 8 题 | **160 题** | 训练用 $0.5\,\text{EM}+0.5\,\text{F1}$；测试同报 **EM** 与 **F1** |
| **`mmlu_pro`** | `GDesigner/datasets/mmlu_pro/mmlu_pro_200.jsonl` | 32 题 | 8 题 | **160 题** | Accuracy（A–J 单选精确匹配） |

- `train` 与 `val` 由前 40 题按 `TaskId` 固定种子（`seed=42`）分组切出，`set(train_ids) & set(val_ids) == ∅`。
- **超参与标尺分工无歧义**：
  - 仅在 **32 题 `train` 训练集**上估计并冻结成本归一化标尺 $C_{\text{ref}}$（固定为必采参考多人图 `RefMulti-4` 在 32 道训练题上的平均总 Token 数）；
  - 仅在 **8 题 `val` 开发集**上选定 $(\lambda_0, \tau_{\text{temp}}, \beta)$ 及 `B_Router` 的最优固定多人图，绝不偷看 160 题 Held-Out 测试集。
- **评分与恒等式统一口径**：
  - `hotpotqa` 在**采集、独立复跑、路由标签与测试净效用 $\bar{U}_\lambda$** 中全部统一使用组合分 $s(x, G) = 0.5\,\text{EM} + 0.5\,\text{F1}$（测试表同步单列 EM 与 F1）；二元 $\text{PRR}_{\text{all}} - \text{NTR}_{\text{all}}$ 恒等式在 `hotpotqa` 上严格对应 **$\Delta\text{EM}$**。
  - `mmlu_pro` 全部统一使用 $s(x, G) = \text{Acc} \in \{0, 1\}$。

---

## 2. 模型、API 与统一干净执行器配置

- **LLM 后端**：`qwen-flash`（沿用本地 `.env` 尾号 `-mjA` Key，`enable_thinking=false`，`max_tokens=1000`）。
- **同温对齐协议**：全部对比方法（含 `Solo-Matched` 单智能体锚点）统一采用 **`temperature = 0.2`**，既压低 Bellman 采集方差，又消除历史 `Vanilla (T=0)` 与多智能体 `T=1.0` 之间的温度混杂。
- **冻结语义编码器**：`sentence-transformers/all-MiniLM-L6-v2`（`FrozenMiniLMTokenEncoder`，提取池化前词元隐状态 `H_tok [L_x, 384]` 与角色描述嵌入 `[R, 384]`）。
- **统一规范化执行器（全部对比组 100% 锁死一致，杜绝执行器与缓存顺序混杂）**：
  1. **执行前先规范化**：任何轨迹 $\tau$ 在执行前均先映射为唯一规范图 `(c_roles, c_edges)`，按规范节点编号调用 worker 与拼接前驱/汇聚器提示词（保证同构轨迹 `[B, A]` 与 `[A, B]` 产生 100% 相同的完整提示词，复用 `canonical_graph_key` 缓存无偏差）；
  2. 单遍拓扑执行（`num_rounds = 1`，彻底废除原版无记忆第 2 轮覆写）；
  3. $N = 1$ 时执行 **Solo Bypass**（直出 $v_0$ 答案，跳过 `decision_node`）；
  4. $N \ge 2$ 时 `decision_node` **仅连接终态前沿叶节点**（$\zeta_u^{(N)} = \mathbb{I}[d_u^{\text{out}}=0] = 1$）。
- **净效用公式**：$U_\lambda(x, G) = s(x, G) - \lambda \cdot \frac{C_{\text{tok}}(x, G)}{C_{\text{ref}}}$（$C_{\text{ref}}$ 由 32 道训练题上的 `RefMulti-4` 平均总 Token 固定）。

---

## 3. 两阶段先导执行流程

### 阶段 A：零 API 预算预演 $\to$ 离线前缀树采集 + 固定终局双图独立复跑验真
1. **零 API 确定性预算预演（付费前必跑）**：
   - 运行 `prefix_mu_arg/collector.py --dry_run`，对双域全部 80 题输出精确的**轨迹数、去重后唯一规范图数、工作节点 API 调用数、汇聚器 API 调用数**，以及 `B_Router` 必采固定图菜单在 32 训 / 8 开发题上的 100% 覆盖率，确认账单后再付费采集。
2. **离线前缀树 + `B_Router` 必采图统一采集（40 题 = 32 训 + 8 开发）**：
   - 树采集预算（冻结）：$K_0=2, K_1=2, K_2=2, K_3=1, K_4=1$（支路 1 前沿全汇合、支路 2 并行根/链式精炼），使用 `canonical_graph_key` 缓存同构图执行结果，使用有序 `trajectory_key` 保存父子结构与 `status`；
   - **`B_Router` 必采固定菜单（确保 100% 配对标签覆盖，与树内图按 `canonical_graph_key` 自动去重）**：
     - 固定 Solo：`Solo-Fixed`（固定使用领域主角色 `Knowlegable Expert`）；
     - 固定多人图菜单 2 张：`Chain-3`（`Knowlegable Expert -> Critic -> Historian`）与 `RefMulti-4`（双根汇合钻石 `Knowlegable Expert, Mathematician -> Critic -> Knowlegable Expert`，同时作为 $C_{\text{ref}}$ 标尺图）。
3. **固定终局双图独立复跑检验（Re-Execution Retention Check，使用独立 `batch_id=2` 绕开缓存）**：
   - **严格样本筛选**：仅从 8 题开发集的**非空 `EXPANDED` 前缀**中，筛选第 1 批 Bellman 判定**最优扩展严格优于 `STOP`**（$Q_\lambda^*(a^*) > V_{\text{stop}}^\lambda, a^* \neq \text{STOP}$）的前缀，并明确报告入选题数 $n_{\text{reexec}}$（绝不把选 `STOP` 的前缀混入做同图重跑）；
   - 锁定第 1 批的**起始前缀图 $G(\tau_{<t})$** 与 **Bellman 最优完整终局图 $G(\tau^*(a^*))$**，以 `batch_id=2` 独立执行两张图，主报配对净效用差 $\Delta U_\lambda^{(2)}$ 及 95% 题目聚类 Bootstrap CI。

### 阶段 B：同预算 6 组门控对照（共享完全相同的离线缓存树，零额外采集 API）

| 组别 | 架构与表征 | 训练目标 | 回答的核心判别问题 |
| :--- | :--- | :--- | :--- |
| **`Solo-Matched`** | 单节点直答（同温 `T=0.2`） | 无训练 | 提供无温度混杂的单智能体锚点，用于精确核算 $\text{PRR}_{\text{all}}$ 与 $\text{NTR}_{\text{all}}$ |
| **`B_Router`** | 同一冻结 MiniLM 任务编码器 + 二分类路由头 | 在 `Solo` 与开发集最优固定多人图间按 $U_\lambda$ 路由 | **判别 1（分流 vs. 构图）**：自由构图能否显著超越二选一强路由？ |
| **`O_WholeGraph_1DGRU`** | `1D-GRU + 离散角色计数` | 整图 Listwise（以 $\mathcal{T}_i$ 全部可停机前缀为候选终局） | $2\times 2$ 格 1：旧骨干 + 整图监督 |
| **`O_WholeGraph_FDAGNN`** | `F-DAGNN + OrthoCov` | 整图 Listwise（同上候选终局） | $2\times 2$ 格 2：新架构 + 整图监督（检验前缀监督的独立净收益） |
| **`P_1DGRU`** | `1D-GRU + 离散角色计数` | 前缀 Bellman-Listwise + 链式步级 KL | $2\times 2$ 格 3：旧骨干 + 前缀监督（检验深度图架构的独立净收益） |
| **`Prefix-MU-ARG`** | **`F-DAGNN + OrthoCov` + 联合 $2^t$ 掩码头** | **Warm-Start 归一化 MLE $\to$ 候选集内前缀 Bellman-Listwise + 链式步级 KL** | $2\times 2$ 格 4：完整核心方法（先导先固定开发集选出的 $\lambda_0$ 跑通，再测 $\lambda$-AdaLN 多预算扫描） |

- **必报过程诊断指标（固定分母 $n_d = 160$）**：
  - 主指标（HotpotQA EM/F1、MMLU-Pro Acc）、题均 Token $\bar{C}_{\text{tok}}$、净效用 $\bar{U}_{\lambda_0}$、$\text{PRR}_{\text{all}}$、$\text{NTR}_{\text{all}}$（校验 $\Delta\text{Acc} \equiv \text{PRR}_{\text{all}} - \text{NTR}_{\text{all}}$）；
  - 采集与推理诊断：各深度 `EXPANDED` 前缀数、候选覆盖率、推理期选中**候选集外动作（OOC）比例及 OOC 样本独立收益**；
  - 精确图结构探针：`Solo` 率、多父汇合率 `MPR`、无向圈秩率 `UCR`、弱连通分量 `WCC`、前沿收敛比 `FCR`、角色语义体积 $\text{Vol}_{\text{sem}}$。

---

## 4. 产物保存路径（本地保存，`.gitignore` 屏蔽不入库）

统一落盘至 `魔改idea/arg-designer-agent/results/pilot_prefix_mu_arg/{hotpotqa,mmlu_pro}/`：
- **离线前缀树缓存**：`prefix_trees_trainval.json`（含 `trajectory_key`、`canonical_graph_key`、`status`、`score`、`tokens`、`raw_outputs`）
- **独立复跑验真记录**：`reexec_retention_check.json`
- **模型权重**：`checkpoints/{b_router,o_whole_1dgru,o_whole_fdagnn,p_1dgru,prefix_mu_arg}_seed42.pth`
- **测试集逐题明细与汇总**：`eval_{method}_seed42.json`、`pilot_summary.json`
- **先导实验诊断报告（跑完后入库）**：`docs/experiments/EXP_02_PILOT_REPORT.md`

---

## 5. 唯一无歧义门控放行判据与确认清单

放行全量五域（996 题 × 3 种子）的**唯一确定判据**（必须同时满足）：
1. **阶段 A 复跑过线**：筛选出的有益扩展前缀（$n_{\text{reexec}} > 0$）在独立复跑 `batch_id=2` 中满足配对净效用差均值 $\Delta U_\lambda^{(2)} > 0$（排除纯胜者诅咒噪声）；
2. **阶段 B 双域宏平均净效用过线**：定义双域等权宏平均净效用 $\bar{U}_{\lambda_0}^{\text{macro}} = \frac{1}{2}(\bar{U}_{\lambda_0}^{\text{HotpotQA}} + \bar{U}_{\lambda_0}^{\text{MMLU-Pro}})$：
   - `Prefix-MU-ARG` 在 $\bar{U}_{\lambda_0}^{\text{macro}}$ 点估计上**同时高于 `B_Router` 与 `O_WholeGraph_FDAGNN`**；
   - 且上述两项对比的题目聚类 Bootstrap 95% CI 中至少一项下界 $> 0$，同时任意单域主指标相对 `Solo-Matched` 不低于非劣界 $-1.0\%$。
   - 若未达标，则停止扩五域，直接基于 $2\times 2$ 与 `B_Router` 诊断表决定是收敛为自适应路由还是重调机制。

- [ ] 审阅零 API 预演脚本输出的**精确去重图数、API 调用总数与 `B_Router` 覆盖率**
- [ ] 确认付费预算后启动阶段 A（离线采集 + 独立复跑验真）
