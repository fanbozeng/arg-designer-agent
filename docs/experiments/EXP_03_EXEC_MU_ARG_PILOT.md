# EXP-03 实验前对齐文档：EXEC-MU-ARG（执行反馈动态多智能体图扩展）双域先导验证

- **实验分支**：`exp/prefix-mu-arg`（不触碰 `main` 与其他仓库）
- **立项依据**：[EXP_02_PILOT_REPORT.md](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/experiments/EXP_02_PILOT_REPORT.md) 暴露了纯执行前图生成的两大硬天花板：（1）未执行任何推理前仅靠题干嵌入无法可靠区分“单人已稳”与“需多人纠错”；（2）自由 $11 \times 2^t$ 动作空间在小样本单次采样下 OOC 率高达 98.8%。同时，EXP-02 发现**异构专家独立并行 + 前沿汇聚**在 MMLU-Pro 上拿到全场最高准确率（74.38%, `+7.50%` over Solo），且 `qwen-flash` 原生支持 `logprobs=True`（零额外 API 费用获取逐 token 置信度）。
- **核心创新点（CCF-A 定位）**：将多智能体 DAG 构造从“执行前一次性盲猜”升级为**闭环执行感知的动态边际效用图扩展（`EXEC-MU-ARG`）**——每执行一步即观测真实回答的 `logprobs` 置信度/熵、跨专家共识分歧与回答语义正交残差（`Exec-OrthoCov`），动态决定 **`STOP`（早停）/ `EXPAND_PARALLEL`（无污染异构并行）/ `EXPAND_VERIFY`（分歧定向多父验证）**。

---

## 1. 方法设计（`EXEC-MU-ARG`）

### 1.1 第 0 步锚定（消除单人角色漂移）
- 每道题第 1 步固定执行最稳通用角色 `Knowlegable Expert`（`Solo` 锚点），零额外开销采集其完整回答、抽取答案、Token 数及 `logprobs` 统计量（答案段平均对数概率、最低对数概率、答案熵、Top-1/Top-2 概率差）。

### 1.2 在线执行状态特征 $s_t$（$t = 1, \dots, N_{\max}-1, \; N_{\max}=5$）
每完成一步推理后，策略网络观测实时执行状态：
1. **任务与预算上下文**：冻结 MiniLM 题干表示 + 成本惩罚系数 $\lambda$；
2. **置信度与不确定性（来自 `logprobs`）**：当前节点及历史节点的答案置信度、答案熵、Top-1/Top-2 边际差；
3. **跨专家共识信号（$t \ge 2$）**：当前所有前沿专家的答案一致率、唯一候选答案数、置信度加权投票领先优势（`weighted_margin`）；
4. **回答级正交语义覆盖（`Exec-OrthoCov`）**：将第 $t$ 个专家的**实际推理文本嵌入**向此前已有推理文本张成的子空间做正交投影，计算新增有效信息残差 $\delta_t^{\text{exec}}$（区别于传统仅看静态角色描述的做法）。

### 1.3 高信噪比结构化图扩展动作空间
在每一步 $t \in \{1, \dots, 4\}$，策略在以下 3 类清晰图操作中做选择（训练目标为离线前缀 Bellman 最优价值 $Q_\lambda^*(s_t, a)$）：
- **`STOP`**：
  - 若 $t=1$：直接返回 Solo 答案（**0 汇聚器开销**）；
  - 若 $t \ge 2$ 且当前前沿专家答案完全一致：直接返回共识答案（**0 汇聚器开销**）；
  - 若 $t \ge 2$ 且存在分歧：调用 1 次前沿叶节点汇聚器拍板。
- **`EXPAND_PARALLEL(r_t)`**：按与题干及已用角色正交度排序，新增下一个异构专家 $r_t$，**入边为 0**（独立并行推理，避免长链上下文污染）。
- **`EXPAND_VERIFY(r_t)`**：仅在出现分歧时，新增一个批判/验证专家（`Critic` / `Verifier`），**入边连向当前分歧的前沿叶节点**（定向多父汇合验证），再输出综合裁决。

---

## 2. 受控实验设置与 6 组公平对比

- **数据划分（与 EXP-01、EXP-02 100% 对齐，可直接跨表对比）**：
  - `HotpotQA`：Train 32 / Val 8 / Held-Out Test 160（主分数 $S = 0.5\,\text{EM} + 0.5\,\text{F1}$，另报 EM 与 F1）；
  - `MMLU-Pro`：Train 32 / Val 8 / Held-Out Test 160（主分数 Acc）。
- **统一推理底座**：`qwen-flash`，`temperature=0.2`，`logprobs=True`，`top_logprobs=5`，成本标尺 $C_{\text{ref}}$ 沿用 EXP-02 冻结值（HotpotQA `9834.9 tok`，MMLU-Pro `7172.0 tok`），主评测点 $\lambda_0 = 0.05$（另报 $\lambda \in \{0.0, 0.05, 0.15\}$ 帕累托曲线）。
- **6 组强基线与消融（同批测试集、同执行器）**：
  1. `Solo-Matched`：固定 `Knowlegable Expert`（$N=1$）
  2. `SC@3`：同角色 `Knowlegable Expert` 3 路独立并行多数投票（强单角色自洽基线）
  3. `SC@5`：同角色 `Knowlegable Expert` 5 路独立并行多数投票（高成本自洽上限）
  4. `HetParallel-5`：5 异构专家独立并行 + 汇聚器（EXP-02 发现的 74.38% 强结构）
  5. `PreExec Prefix-MU-ARG`：EXP-02 执行前图生成基线（直接检验“执行反馈在线决策”相对“执行前盲猜”的净增益）
  6. **`EXEC-MU-ARG`**（完整版）+ 零额外 API 消融（`w/o logprobs`、`w/o VERIFY`）

---

## 3. 精确预算估算（大幅低于 EXP-02）

由于异构并行节点彼此独立，每题只需执行 5 个并行专家 + 最多 3 次分歧验证/汇聚（共约 **8–9 次 API 调用/题**，比 EXP-02 的 144 次/题省 **16 倍**）：
- **训练集采集（双域 80 题）**：约 **720 次 API 调用**（预计耗时 **3–4 分钟**）；
- **测试集评估（双域 320 题 × 6 组去重后）**：每题缓存 5 路 `SC` + 5 路异构并行 + 按需验证/汇聚，约 **3,200–3,800 次 API 调用**（预计耗时 **15–20 分钟**）；
- **总计**：约 **4,000–4,500 次 API 调用**（不足 EXP-02 总调用量的 1/4）。

---

## 4. 唯一无歧义门控放行判据（决定是否扩全量五域 × 3 种子）

同时满足以下 3 条即放行全量五域（996 题 × 3 种子）：
1. **双域等权宏平均净效用 $\bar{U}_{0.05}^{\text{macro}}$ 点估计全面领先**：`EXEC-MU-ARG` 同时高于 `Solo-Matched`、`SC@3`、`SC@5`、`HetParallel-5` 与 `PreExec Prefix-MU-ARG`；
2. **统计显著性**：`EXEC-MU-ARG` 相对 `Solo-Matched` 或 `SC@5` 的双域宏平均净效用差，其题目聚类 Bootstrap 95% CI 下界 $> 0$；
3. **分域安全底线**：HotpotQA 主分数相对 `Solo-Matched` 不低于 `-0.5%`（彻底消除负迁移），且 MMLU-Pro 准确率严格高于 `Solo-Matched`。

---

## 5. 产物落盘路径（本地 `.gitignore` 屏蔽，报告入库）

- 缓存与结果：`魔改idea/arg-designer-agent/results/pilot_exec_mu_arg/{hotpotqa,mmlu_pro}/`
- 诊断报告（跑完入库）：`docs/experiments/EXP_03_EXEC_MU_ARG_REPORT.md`
