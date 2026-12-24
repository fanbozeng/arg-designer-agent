# 面向高效可靠推理的大语言模型多智能体通信拓扑优化与平台实现

> **学位类型**：电子信息（专业硕士）学位论文初稿  
> **全文结构**：中文摘要 → Abstract → 目录 → 表目录 → 图目录 → 六章正文 → 参考文献 → 致谢 → 攻读硕士学位期间取得的研究成果  
> **数据口径说明**：第三章全部实测指标与配图对齐 `GDesigner/docs/reports/paper_draft_zh_v2.md`，第四章全部实测指标与配图对齐 `arg-designer-agent/docs/reports/paper_draft_zh_v2.md`，第五章全部系统架构、数据表结构、接口与测试用例对齐 `TopoOpt-MAS` 实测代码库。

---

## 摘 要

基于大语言模型（Large Language Models, LLMs）的多智能体系统（Multi-Agent Systems, MAS）通过为不同智能体赋予差异化专家角色并组织多轮交互，在复杂代码生成、多步数学推理与跨文档多跳问答等任务中展现出超越单一模型的群体推理潜力。在这类系统中，决定“派谁参与、谁与谁通信、信息沿何种方向流动以及协作何时终止”的**通信拓扑结构**直接制约着系统的推理准确率、Token 经济开销与对抗安全性。然而，现有多智能体拓扑设计方法在面对大规模实际部署时普遍面临四重共性瓶颈：其一，固定模板或稠密可学习拓扑引入大量双向环路回音室与冗余上下文；其二，整图级粗粒度强化学习奖励归因方差大，且“图稀疏但全员照常调用”的伪稀疏执行使边剪枝无法转化为真实开销降幅；其三，动态自回归建图范式采用扁平一维序列编码，缺乏前缀图结构与能力覆盖感知，在离线偏好对齐中易受 $O(n)$ 节点项与 $O(n^2)$ 连边项的二次梯度失衡影响，且无约束采样频繁诱发同质角色克隆与强底座负迁移；其四，学术研究原型与工程实践脱节，缺乏支持双范式拓扑引擎、安全沙箱代码校验、隐蔽对抗压测与成本审计的一体化管理平台。

围绕上述科学与工程问题，本文按照“**固定规模在线图剪枝 → 动态规模离线偏好生成 → 一体化评测管理平台落地**”的技术主线开展系统研究，主要研究内容与成果如下：

1. **提出了面向固定规模专家池的连续无环约束与反事实边级剪枝框架 `SparoDAG`（第三章）**。针对任务条件化建图中的双向环路与信用分配难题，设计了任务条件化图调制模块（两层 `GATv2` 与层间零初始化 `FiLM`）、连续无环有向解码模块（非对称发送/接收双投影与 $s=N$ 尺度 `DAGMA` 连续无环正则，理论证明其 M-矩阵全局稳定性）、无价值网络的成本感知反事实边级策略优化模块（同题 $K=4$ 组采样下以条件均值差估计单边因果优势）以及锚点保护的活跃子图物理剪枝模块（直接物理跳过孤立节点，打通稀疏度至真实 API/Token 降本的闭环）。在涵盖代码、跨学科、数学与多跳问答的 5 大基准 996 道严格留出测试题上，`SparoDAG` 取得 5 域宏平均 `77.99%` EM / `80.46%` F1（全量 996 题相对同源 `G-Designer` 配对 Bootstrap $p < 0.0001$），平均推理 Token 压降至 `1.49M`（较主流可学习基线节省 `32.3%–64.6%`），在 `MMLU-Pro` 10 方法隐蔽卧底攻击中掉幅最小（`-0.62%`）并自动拦截 `70.1%` 污染源触发。
2. **提出了面向动态规模团队的正交信息增益与梯度均衡自回归拓扑生成框架 `OrthoDAG`（第四章）**。针对固定规模剪枝仍需预设人数 $N$ 的边界以及自回归生成的克隆坍塌与梯度失衡问题，设计了融合前沿感知双向有向图注意力与 Tikhonov–Cholesky 可微正交子空间投影的前缀编码器（参数量相对角色池规模 $|\mathcal{R}|$ 保持 $O(1)$ 恒定），在静态角色能力子空间上证明同质克隆的正交覆盖增益严格为零并据此导出正交无放回解码掩码；在离线对齐端构建零外部题增量的字典序双轨偏好池，并通过节点–边均衡配比（$\alpha=0.5$，将共享编码器上的梯度范数比由 `9.2×` 压至 `1.1×`）与 `DPOP-cDPO` 正样本防偏移保护实现纯 CPU `15.36 秒` 离线训练。在同一 5 域 996 题评测床上，`OrthoDAG` 实现 5 域全部单域最优（宏平均 `79.09%` EM / `81.82%` F1，相对 `ARG-Designer` 全量配对 Bootstrap $p < 0.0001$）、全场多智能体最低实测 Token（`1.33M`）与严格零角色重复（`0/996`），并在 `qwen-plus`（`+6.45%`）、`DeepSeek-V4.1-Flash`（Strict Plus `79.59%`，`+3.26%` 且省 `32.1%` Token）及双年竞赛数学 `AIME 2025/2026`（`+10.00%`）上展现出显著泛化优势。
3. **设计与实现了多智能体通信拓扑自动优化与评测管理平台 `TopoOpt-MAS`（第五章）**。采用四层 B/S 架构（Web 交互层 + FastAPI 异步服务与 RBAC 鉴权层 + 双范式热插拔拓扑引擎层 + 子进程安全沙箱与 SQLite 持久化层），设计 6 张核心关系数据表与 17 个 RESTful 接口，完整落地模型底座与专家角色池热扩展、双引擎 DAG 实时可视化推理对比、轻量化训练与权重版本发布、基于 `python -I` 子进程超时强杀的代码安全沙箱、隐蔽对抗压测与多维度 Token 成本审计功能，并通过自动化端到端功能测试（`7/7` 用例全通）与毫秒级建图性能压测验证。

**关键词**：大语言模型；多智能体系统；通信拓扑优化；有向无环图；反事实强化学习；正交子空间投影；偏好对齐；评测管理平台

---

## Abstract

Multi-Agent Systems (MAS) powered by Large Language Models (LLMs) achieve remarkable reasoning and programming capabilities through role specialization and multi-round collaboration. Within such systems, the **communication topology**—which governs agent recruitment, directed message routing, and termination—fundamentally determines reasoning accuracy, token efficiency, and adversarial robustness. However, existing automated topology optimization paradigms suffer from four intertwined bottlenecks: (1) dense or cyclic communication graphs induce echo chambers and heavy token overhead; (2) graph-level reinforcement learning suffers from high credit-assignment variance, while "pseudo-sparse" execution still invokes isolated agents at inference time; (3) autoregressive graph generators rely on flat 1D prefix encodings that ignore DAG structure and capability coverage, encounter quadratic edge-over-node gradient imbalance during offline preference alignment, and collapse into homogeneous role cloning; and (4) research prototypes lack an integrated engineering platform for visualization, sandboxed evaluation, adversarial stress-testing, and cost auditing.

To address these challenges, this thesis establishes an end-to-end research and engineering progression from **fixed-scale online pruning**, to **dynamic-scale offline preference-aligned generation**, and finally to a **full-stack management platform**:

1. **`SparoDAG` for Fixed-Scale Online Acyclic Pruning (Chapter 3).** We introduce Task-Conditioned Graph Modulation (two-layer `GATv2` with zero-initialized `FiLM`), Continuous Acyclic Directed Decoding (asymmetric dual projection with $s=N$ `DAGMA` log-determinant regularization), Critic-Free Counterfactual Edge-Level GRPO (estimating per-edge causal advantages from same-query $K=4$ rollouts), and Anchor-Guarded Physical Pruning (physically skipping isolated agents). Across 5 benchmarks (996 strictly held-out tasks), `SparoDAG` achieves `77.99%` macro EM / `80.46%` macro F1 ($p < 0.0001$ vs. `G-Designer`) while cutting average inference tokens to `1.49M` (`32.3%–64.6%` reduction) and automatically intercepting `70.1%` of stealthy adversarial triggers on `MMLU-Pro`.
2. **`OrthoDAG` for Dynamic-Scale Orthogonal Autoregressive Generation (Chapter 4).** To overcome fixed-size constraints and role-cloning collapse, we propose a structural and orthogonal-coverage prefix encoder combining bidirectional DAG attention with differentiable Tikhonov–Cholesky subspace projection (maintaining $O(1)$ parameter complexity with respect to role-pool size $|\mathcal{R}|$). We prove geometrically that homogeneous role cloning yields strictly zero orthogonal coverage gain in the static role subspace, motivating a hard without-replacement mask (`OrthoMask`). For offline alignment without extra training queries, we construct a lexicographic dual-track preference pool and gradient-balanced `Bal-GraphDPO` ($\alpha=0.5$, reducing edge-to-node gradient norm ratio from `9.2×` to `1.1×`, training in `15.36s` on CPU). On the same 996 held-out tasks, `OrthoDAG` ranks first on all 5 domains (`79.09%` macro EM / `81.82%` macro F1, $p < 0.0001$ vs. `ARG-Designer`), achieves the lowest MAS token cost (`1.33M`) with zero duplicate roles (`0/996`), and generalizes strongly across `qwen-plus` (`+6.45%`), `DeepSeek-V4.1-Flash` (`+3.26%` Strict Plus, `-32.1%` tokens), and `AIME 2025/2026` (`+10.00%`).
3. **`TopoOpt-MAS` Management & Evaluation Platform (Chapter 5).** We architect and implement a four-layer B/S platform integrating both `SparoDAG` and `OrthoDAG` engines via FastAPI, SQLite (6 normalized tables), RBAC access control, interactive DAG visualization, subprocess-isolated Python execution sandboxing with hard timeout termination, adversarial stress-testing, and token cost auditing, verified by end-to-end automated tests (`7/7` passed) and millisecond-level CPU latency benchmarks.

**Keywords**: Large Language Models; Multi-Agent Systems; Communication Topology Optimization; Directed Acyclic Graph; Counterfactual Reinforcement Learning; Orthogonal Subspace Projection; Preference Alignment; Evaluation Management Platform

---

## 目 录

- **第一章 绪论**
  - 1.1 研究背景与意义
  - 1.2 国内外研究现状
    - 1.2.1 固定协作协议与动态路由研究现状
    - 1.2.2 可学习图剪枝、图扩散与强化学习拓扑优化研究现状
    - 1.2.3 自回归与生成式动态拓扑设计研究现状
  - 1.3 研究内容
  - 1.4 论文组织框架
- **第二章 理论基础与相关技术**
  - 2.1 大语言模型多智能体通信图建模
  - 2.2 图神经网络与连续可微无环约束
  - 2.3 策略优化与离线偏好对齐理论
  - 2.4 底座大语言模型与嵌入模型选型依据
  - 2.5 本章小结
- **第三章 基于连续无环约束与反事实边级优化的多智能体有向无环拓扑剪枝（`SparoDAG`）**
  - 3.1 引言
  - 3.2 问题概述与形式化定义
  - 3.3 `SparoDAG` 模型整体架构
  - 3.4 实验与分析
  - 3.5 本章小结
- **第四章 基于正交信息增益与偏好对齐的多智能体有向无环拓扑自回归生成（`OrthoDAG`）**
  - 4.1 引言
  - 4.2 问题形式化与约束目标
  - 4.3 `OrthoDAG` 模型整体架构
  - 4.4 实验与分析
  - 4.5 两类拓扑优化范式跨章综合对比与本章小结
- **第五章 多智能体通信拓扑自动优化与评测管理平台设计与实现（`TopoOpt-MAS`）**
  - 5.1 系统需求分析
  - 5.2 系统总体架构与数据库设计
  - 5.3 核心功能模块详细设计与实现
  - 5.4 系统功能测试与性能测试
  - 5.5 本章小结
- **第六章 总结与展望**
  - 6.1 工作总结
  - 6.2 工作展望
- **参考文献**
- **致 谢**
- **攻读硕士学位期间取得的研究成果**

---

## 表 目 录

- `表 2.1` 生成式大语言模型选型与受控推理配置对比
- `表 2.2` 语义嵌入模型选型对比
- `表 3.1` 5 大核心基准（996 道 Held-Out）与 2 项竞赛数学零样本迁移基准统计
- `表 3.2` 5 大核心基准 996 道 Held-Out 测试题主实验准确率总表（15 方法统一受控对比）
- `表 3.3` 核心 5 域 Held-Out 推理总 Token 逐域精确对比表
- `表 3.4` 全量 5 域 996 题严格控制变量四模块完整消融实验（`seed = 42`）
- `表 3.5` 全 5 域真实拓扑剪枝对照案例明细
- `表 3.6` 独立 3-Seed 从头重训稳定性与统计显著性检验（`HumanEval+` 124 Held-Out）
- `表 3.7` 全量 996 题逐题配对统计显著性检验（`SparoDAG` vs. `G-Designer`）
- `表 3.8` 三大核心超参数单变量灵敏度扫描（含 5-Seed 成本权重扫描）
- `表 3.9` `MMLU-Pro` 10 方法低方差受控隐蔽攻防对比
- `表 3.10` `MMLU-Pro` 规模翻倍扩展（$N = 5 \to 10$）与单线程 CPU 建图延迟
- `表 3.11` 强推理底座跨模型迁移对比（`DeepSeek-V4.1-Flash` & `qwen-plus`）
- `表 3.12` 双年竞赛数学跨年零样本迁移对比（`AIME 2024 → AIME 2025/2026`）
- `表 3.13` 等算力缩放曲线对照（`SC@1–20` vs. `SparoDAG`）与 `MMLU-Pro` 发言语义信息效率量化
- `表 3.14` 全量 5 域 996 题四象限结果转移统计（`SparoDAG` vs. `G-Designer` / `Vanilla`）
- `表 4.1` 5 大评测基准统计与统一自动评判标准
- `表 4.2` 5 大核心基准 996 道 Held-Out 测试题主实验对比（`OrthoDAG` vs. 17 组基线）
- `表 4.3` 996 题逐题配对统计显著性检验（`OrthoDAG` vs. `ARG-Designer`）
- `表 4.4` 全量 5 域 996 题严格控制变量消融（20 组全覆盖）
- `表 4.5` `TopoCov` 内部双支路细粒度控制变量消融
- `表 4.6` 公平性归因对照（仅加去重掩码 / 同源 `LexPref-Pool` SFT / `HotpotQA` 同 5 角色池）
- `表 4.7` 跨强模型底座、跨代码数据集与双年竞赛数学零样本迁移对比
- `表 4.8` 全量 5 域 996 题测试期隐蔽系统提示词注入攻击对比
- `表 4.9` `MMLU-Pro`（$\tau=0.2$）8 方法横向隐蔽对抗对比
- `表 4.10` 3-Seed 重训稳定性对照与关键超参数灵敏度分析
- `表 4.11` 轻量化生成器系统开销与角色池规模 $O(1)$ 可扩展性评测
- `表 4.12` 冻结权重零样本未见角色热插拔评测与等算力缩放对比
- `表 4.13` `MMLU-Pro`（160 题）真实智能体发言矩阵冗余度与单位调用信息密度检验
- `表 4.14` 5 大基准真实代表性拓扑对照案例
- `表 4.15` 全量 5 域 996 题四象限结果转移统计（`OrthoDAG` vs. `Vanilla` / `ARG-Designer`）
- `表 4.16` 第三章（`SparoDAG`）与第四章（`OrthoDAG`）两类多智能体通信拓扑优化范式全景对比
- `表 5.1` `TopoOpt-MAS` 平台 6 张核心数据库表结构汇总
- `表 5.2` `TopoOpt-MAS` 平台核心功能与 RBAC / 沙箱自动化测试用例及结果
- `表 5.3` `TopoOpt-MAS` 平台建图延迟与安全沙箱压力测试结果

---

## 图 目 录

- `图 1.1` 本文主要研究内容与三章递进闭环
- `图 1.2` 全文六章组织框架
- `图 3.1` `SparoDAG` 总体框架架构图
- `图 3.2` 5 域与 3 域核心宏平均帕累托效率对比图
- `图 3.3` 5 大基准分域与宏平均 Accuracy vs. Token 气泡对比图
- `图 3.4` `DAGMA` 连续无环惩罚收敛轨迹与 `CE-GRPO` 跨批次稀疏化动态
- `图 3.5` `MMLU-Pro` 真实拓扑剪枝案例对照（`Complete` vs. `G-Designer` vs. `SparoDAG`）
- `图 3.6` `SparoDAG` vs. `G-Designer` 跨任务真实逐轮协作对话与 `AGPP` 剪枝对照
- `图 3.7` `HumanEval/68` 3–4 人有序协作 vs. `G-Designer` 幻觉共振对照示意图
- `图 3.8` `MMLU-Pro 7279` 3–4 人协同并跳过 `Critic` 节点对照示意图
- `图 3.9` `HumanEval+` 独立 3-Seed 稳定性与统计显著性对比图
- `图 3.10` 三大核心超参数灵敏度分析图（含 5-Seed 成本权重扫描）
- `图 3.11` `MMLU-Pro` 10 方法隐蔽对抗掉幅排序与攻击态推理开销对比图
- `图 3.12` `MMLU-Pro` $N = 5 \to 10$ 团队规模扩展与 $N = 5 \dots 100$ 单线程 CPU 建图延迟图
- `图 3.13` `MMLU-Pro` 与 `AQuA-RAT` 等算力缩放曲线（`SC@1–20`）及单位调用语义信息效率对比图
- `图 3.14` 全量 5 域 996 题四象限转移（`SparoDAG` vs. `G-Designer`）及双体制分层对比图
- `图 4.1` 自回归多智能体拓扑生成的两项实证失效诊断图
- `图 4.2` `OrthoDAG` 总体方法框架架构图
- `图 4.3` 全部 15 组多智能体方法分 5 大基准与宏平均帕累托气泡对比图
- `图 4.4` 全量 5 域 20 组严格控制变量消融对比图
- `图 4.5` 两阶段离线训练收敛轨迹与节点–边梯度均衡诊断（`9.2× → 1.1×`）
- `图 4.6` 跨强模型底座、跨代码数据集与双年竞赛数学（`AIME 2025/2026`）零样本迁移对比图
- `图 4.7` 全量 5 域 996 题隐蔽对抗鲁棒性与 `MMLU-Pro` $\tau=0.2$ 八方法对抗帕累托前沿
- `图 4.8` 3-Seed 独立稳定性、双超参灵敏度及角色池 $5 \to 100$ 规模 $O(1)$ 参数扩展四联图
- `图 4.9` `MMLU-Pro` 与 `AQuA-RAT` 等算力单模型采样饱和曲线（`SC@1–20`）及未见角色热插拔对比图
- `图 4.10` 跨 5 域角色零冗余消除与任务难度自适应团队规模分布图
- `图 4.11` `OrthoDAG` 跨难度自适应拓扑四域案例对照图
- `图 4.12` 全量 5 域 996 题四象限转移（`W→C` 救回 vs. `C→W` 误伤）及双体制分层对比图
- `图 5.1` `TopoOpt-MAS` 双引擎实时拓扑工作台（浅色工程模式）
- `图 5.2` `TopoOpt-MAS` 双引擎实时拓扑工作台（暗黑极客模式）

---

# 第一章 绪论

## 1.1 研究背景与意义

近年来，以大语言模型（Large Language Models, LLMs）为核心驱动的通用人工智能技术取得了跨越式发展。从早期的零样本提示与思维链（Chain-of-Thought, CoT）推理，到自洽多数投票（Self-Consistency, SC）与工具增强型单体智能体，单一模型的语言理解与符号推演能力不断刷新基准上限。然而，面对高复杂度算法合成、多步竞赛数学推演、长上下文多跳事实核验以及工程级软件开发等综合任务，单一模型在单次生成中仍受限于有限的内部注意力分配与自检盲区，容易出现逻辑跳步、边界条件遗漏或局部幻觉。

为突破单模型推理上限，基于大语言模型的多智能体系统（Multi-Agent Systems, MAS）应运而生。通过为多个智能体赋予互补的专家角色（如算法设计师、编程专家、测试分析师、数学家与批判审查员等）并组织多轮信息交互，多智能体系统能够以“分工生成—交叉审校—共识聚合”的方式显著提升复杂任务的求解可靠性。大量实证研究表明，决定多智能体系统最终表现的关键因素不仅是底座大语言模型自身的参数规模，更在于智能体之间的**通信拓扑结构（Communication Topology）**——即团队由多少名、哪几类专家构成，消息沿何种有向边传递，以及协作在何时终止。

尽管多智能体协作展现出可观的精度增益，但在真实生产环境与高并发业务场景中，通信拓扑设计正面临突出的“效率—精度—安全”三角矛盾：
1. **高昂的通信 Token 与 API 经济成本**：传统全连接或多轮全员辩论拓扑使上下文长度随智能体数量 $N$ 与交互轮数 $T$ 呈二次方膨胀，单次查询往往消耗数万 Token，严重制约了多智能体系统的实际部署性价比。
2. **结构冗余与噪声传染风险**：稠密或含双向有向环的通信图极易形成“回音室效应”（Echo Chamber），一旦个别节点产生边界幻觉或遭受隐蔽提示词注入攻击，错误信息便会沿稠密连边迅速扩散至全队，反而拉低整体准确率。
3. **动态适配与工程落地工具缺位**：现实任务难度跨度极大（从简单实体问答到高难竞赛数学），固定人数的通信模板难以做到“简题轻算、难题深协”；同时，现有算法大多停留在命令行脚本阶段，缺乏面向研发与评测人员的可视化 DAG 调试、安全代码沙箱、隐蔽对抗压测与 Token 成本审计平台。

因此，深入研究大语言模型多智能体通信拓扑的自动化稀疏无环剪枝与正交动态生成方法，并将两类互补算法封装为安全可控的一体化评测管理平台，不仅具有明确的学术理论价值，也契合专业硕士面向复杂智能系统工程落地的实际需求。

## 1.2 国内外研究现状

围绕如何构造高效、可靠的多智能体通信拓扑，国内外学术界与工业界已开展大量探索，按拓扑生成范式的演进脉络可分为以下三类方向。

### 1.2.1 固定协作协议与动态路由研究现状

早期多智能体系统主要采用人工预设的静态拓扑或规则化交互协议。例如，链式流水线（`Chain`）将复杂任务按固定角色顺序串行传递；中心星型结构（`Star`）通过单一协调者汇总所有专家发言；多智能体辩论（`LLM-Debate`）让全员在多轮中交叉质疑以提升数学与事实推理准确度。此外，`CAMEL`、`ChatDev`、`MetaGPT` 与 `AutoGen` 等经典框架将软件工程标准作业程序（SOP）固化为预设通信图，在特定垂类任务上取得了良好效果。然而，这类静态结构缺乏对查询难度的自适应能力，在简单任务上容易造成严重通信浪费。

为增强协作灵活性，部分工作尝试引入执行期动态路由机制。例如，`DyLAN`（COLM 2024）根据智能体在前期轮次中的历史贡献打分动态筛选后继活跃节点；另有研究结合树搜索或启发式路由规则在推理过程中按需跳过低贡献智能体。但这类方法通常依赖启发式打分或额外 LLM 裁判开销，缺少对全局无环通信结构与长期边际代价的端到端联合优化。

### 1.2.2 可学习图剪枝、图扩散与强化学习拓扑优化研究现状

为实现面向任务查询的端到端通信图设计，近年来大量研究引入图神经网络（GNN）、图结构学习（GSL）与强化学习，在给定 $N$ 名专家的候选池上自动优化通信邻接矩阵。`GPTSwarm`（ICML 2024）首次将多智能体协作建模为可微计算图，利用 `REINFORCE` 策略梯度联合优化连边概率与提示词；`AgentPrune`（ICLR 2025）通过一次性低秩掩码剪除时空图中的冗余通信边；`AgentDropout`（ACL 2025）在训练期引入结构化节点/边随机丢弃以削弱冗余依赖；`G-Designer`（ICML 2025）采用变分图自编码器（VGAE）结合任务节点编码生成任务条件化通信拓扑。

最新前沿工作进一步向离散扩散、关系图建模与强化学习信用分配演进。例如，`GTD`（ACL 2026）将拓扑生成建模为带引导信号的离散图扩散过程；`TopoDIM`（ACL 2026 Findings）利用异构关系图网络建模条件、反馈与辩论三类交互模式；另有基于组相对策略优化与奖励引导的图拓扑优化方法不断涌现。然而，上述固定规模图学习方法普遍存在三重局限：首先，对称内积解码与弱任务调制难以消除双向环路回音室；其次，整图级单轨迹 `REINFORCE` 梯度方差大，无法精细区分单条正向因果边与冗余噪声边；最后，即便边矩阵被高度稀疏化，若底层执行引擎仍每轮遍历全部 $N$ 名专家（“伪稀疏”执行），孤立节点依然消耗大量 LLM API 与 Token 并向聚合阶段注入噪声。

### 1.2.3 自回归与生成式动态拓扑设计研究现状

固定规模剪枝方法虽能在给定 $N$ 人池内大幅削减冗余连边，但仍需预先人为指定候选规模 $N$，无法在“2 人精简问答”与“4–5 人深度编程”之间按需伸缩团队人数。为此，生成式与自回归动态拓扑设计范式成为近年来的新焦点。`MaAS`（ICML 2025）构建智能体超网（Agentic Supernet），按查询复杂度动态采样不同算子组合；`MAS-ZERO`（NeurIPS 2025 Workshop）探索推理期零训练自适应编排；`AnyMAC` 与 `ARG-Designer`（AAAI 2026 Oral）进一步将拓扑构造形式化为条件自回归图生成问题，依据任务查询逐步招募专家角色、预测其与历史前驱的有向连边，直至输出显式终止符 $\texttt{STOP}$。

尽管自回归图生成在团队规模灵活性上迈出了重要一步，但对其底层机理的深入诊断揭示了三项尚未解决的核心瓶颈：（1）现有自回归编码器将不断生长的前缀通信图压缩为一维循环隐状态，既丢失了前缀 DAG 的显式信息流向与前沿节点状态，又无法度量已选团队在语义空间中对任务需求的覆盖缺口；（2）现有训练流程大多局限于正样本监督微调（SFT），缺乏从失败或冗余拓扑中学习的负反馈与成本约束，而直接引入离线成对偏好优化又会遭遇 $O(n)$ 节点项与 $O(n^2)$ 连边项之间的二次梯度失衡，导致终止符边界坍塌；（3）无约束采样极易反复招募高先验频率角色，产生严重同质角色克隆，在更强底座模型上甚至引发“过度改写”的负迁移现象。

## 1.3 研究内容

针对上述固定规模剪枝与动态自回归生成两类范式各自面临的瓶颈，以及多智能体拓扑研发缺乏一体化工程工具的现实需求，本文开展三方面递进式研究（见 `图 1.1`）：

1. **固定规模在线有向无环拓扑剪枝算法研究（`SparoDAG`，第三章）**：面向固定专家池 $N$ 的在线稀疏建图场景，构建任务条件化图调制、非对称无环解码（`DAGMA` 连续无环正则）、成本感知反事实边级策略优化（`CE-GRPO`）与锚点保护物理剪枝（`AGPP`）四模块协同体系，实现无环稀疏化、精细边级信用分配与真实 API/Token 物理降本的端到端闭环。
2. **动态规模正交信息增益自回归拓扑生成算法研究（`OrthoDAG`，第四章）**：面向任务难度跨度大、角色池动态扩展的开放场景，提出结构与正交覆盖联合前缀编码器（`BiDAG-Attn` + `Tikhonov–Cholesky` 正交投影）、基于静态角色子空间同质克隆零覆盖增益性质导出的硬正交无放回解码掩码（`OrthoMask`），以及零外部题增量的字典序双轨偏好池与节点–边梯度均衡离线偏好优化（`Bal-GraphDPO`），在纯 CPU 离线阶段同步实现 5 域全面精度领先、全场最低多智能体 Token 与严格零角色重复。
3. **多智能体通信拓扑自动优化与评测管理平台设计与实现（`TopoOpt-MAS`，第五章）**：将上述两类互补拓扑引擎与模型底座管理、专家角色池热扩展、轻量化训练与版本发布、隔离式子进程代码安全沙箱、隐蔽对抗压测及 Token 成本审计集成为 B/S 架构 Web 管理平台，完成从学术算法到工程系统的完整落地验证。

> **[插图占位：`图 1.1` 本文主要研究内容与“在线剪枝 → 离线生成 → 工程平台”三章递进闭环]**

## 1.4 论文组织框架

本文共分为六章，整体组织框架如下（见 `图 1.2`）：

- **第一章（绪论）**：阐述大语言模型多智能体通信拓扑优化的研究背景与现实意义，系统梳理三类拓扑设计范式的国内外研究现状，凝练本文的核心研究内容与结构安排。
- **第二章（理论基础与相关技术）**：介绍多智能体时空通信图形式化建模、动态图注意力与连续无环约束理论、策略梯度与离线偏好对齐理论，以及主实验底座大语言模型与嵌入模型的选型依据。
- **第三章（固定规模在线拓扑剪枝 `SparoDAG`）**：详细阐述 `SparoDAG` 的四模块设计、连续无环稳定性命题与反事实边级优势性质，给出 PyTorch 风格核心伪代码，并在 5 域 996 题主实验、6 组全量消融、3-Seed 显著性、团队扩展、隐蔽对抗与跨模型/竞赛数学迁移中完成全面验证。
- **第四章（动态规模正交自回归生成 `OrthoDAG`）**：针对第三章固定人数边界引出自回归动态生成范式，系统提出 `OrthoDAG` 的几何投影、梯度均衡对齐与无放回解码机制，完成与 17 组基线的 996 题主对比、20/20 全满消融、全 5 域隐蔽对抗、双强底座/跨数据集/双年 `AIME` 迁移、3-Seed 双方法对照与细粒度错误分析，并在章末对两类拓扑范式进行全景对比。
- **第五章（`TopoOpt-MAS` 评测管理平台设计与实现）**：从需求分析、四层 B/S 架构、6 张核心数据库表设计、四大功能模块实现以及端到端自动化功能与安全沙箱压力测试等方面，完整呈现平台的工程落地过程。
- **第六章（总结与展望）**：总结全文算法创新与系统实践成果，指出当前工作边界并展望未来研究方向。

> **[插图占位：`图 1.2` 全文六章组织框架图]**

---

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

---

# 第三章 基于连续无环约束与反事实边级优化的多智能体有向无环拓扑剪枝（`SparoDAG`）

## 3.1 引言

基于大语言模型（Large Language Models, LLMs）的多智能体系统（Multi-Agent Systems, MAS）在复杂代码生成、多步数学推理与跨文档问答等任务上展现出超越单模型的能力上限。通过为不同智能体赋予差异化专家角色并组织多轮信息交流，群体智能能够在一定程度上弥补个体推理盲区、实现观点交叉验证与错误修正。

然而，随着多智能体通信规模扩大，“如何为给定任务设计高效且鲁棒的通信拓扑”已成为制约系统落地的关键瓶颈。早期研究多依赖人工预设的固定通信结构（如链式 `Chain`、星型 `Star`、树状 `Tree`、随机图 `Random` 或全员辩论 `LLM-Debate`），不仅难以随任务类型与难度自适应调整，更普遍存在严重的通信冗余。近期，一系列可学习拓扑优化与生成式建图方法（如 `GPTSwarm`、`AgentPrune`、`AgentDropout`、`G-Designer`，以及近期提出的 `ARG-Designer`、`GTD` 与 `TopoDIM`）开始探索利用图结构优化、扩散模型或图神经网络自动定制通信图，显著推进了该领域的发展。

尽管上述方法推动了通信拓扑的自动化设计，但在实际部署中，**多智能体协作的收益并不随连接密度单调增长**。过密的跨轮交互不仅使 Prompt Token 随边数与轮数迅速膨胀，还容易在多轮讨论中放大局部错误，甚至在较强底座模型上诱发对正确解答的“过度改写”。从建模、优化到执行的全链路审视，现有基于候选智能体池的拓扑生成与剪枝方法仍面临三个关键挑战：

1. **任务自适应与有向无环结构约束不足**：理想的协作拓扑应随输入查询动态调整，并呈现清晰的单向推理流；然而现有方法或采用任务无关的共享掩码，或缺乏显式的连续无环约束（如对称边打分易形成双向互连），在多轮交互中容易诱发互相强化错误的循环“回音室”。
2. **细粒度边级信用分配与稀疏激励缺失**：由于离散图采样与 LLM 推理不可微，现有方法多依赖高方差的单轨迹策略梯度，且整图级标量奖励将同一张图中关键骨干边与冗余噪声边混为一谈，难以在保持正确率的前提下稳定驱动图结构稀疏化。
3. **拓扑稀疏与执行开销脱节（“伪稀疏”瓶颈）**：在多数基于固定候选池的执行框架中，即便边剪枝降低了邻接矩阵密度，缺乏入边与出边的孤立节点仍会在每轮被常规调用并参与最终汇总，不仅造成无效 API 与 Token 消耗，还可能向聚合阶段引入额外噪声。

![图 3.1：SparoDAG 总体框架架构图（左：本地冻结 MiniLM 语义编码；中上：TCGM 任务条件化图调制与 CADD 非对称连续无环解码；下：无价值网络少样本 CE-GRPO 反事实边级策略优化与 DAGMA 联合目标；右：AGPP 活跃子图物理剪枝与时空协同执行）](../../../GDesigner/docs/figures/fig_arch_sparodag.png)

针对上述三个挑战，本文提出端到端稀疏有向无环通信拓扑剪枝框架 **`SparoDAG`**（图 3.1），在**结构生成、策略优化与推理执行**三个层面建立紧密协同的稀疏无环机制。本文的主要贡献概括如下：

- **任务自适应有向无环拓扑生成（`TCGM` + `CADD`）**：结合两层 `GATv2`、层间零初始化 `FiLM` 调制与非对称双投影解码器，并将连续可微无环约束 `DAGMA`（取 $s=N$ 严格保证 M-矩阵数值稳定性）引入通信概率矩阵优化，从连续空间源头抑制双向环路与固定顺序硬截断偏置。
- **成本感知反事实边级策略优化（`CE-GRPO`）**：提出无价值网络的同题多图并行采样与**整图-单边混合反事实优势估计**，在奖励中联合惩罚边密度与 API 调用占比，实现低方差、细粒度的边级信用分配与稀疏收敛。
- **锚点保护的活跃子图物理剪枝（`AGPP`）**：在推理执行期直接跳过活跃子图之外的孤立专家（0 API、0 Token），并配合无条件保留的领域锚点防止极端退化，将拓扑稀疏度直接转化为真实推理降本，同时在隐蔽对抗场景下结构性隔离故障节点。
- **跨 5 大基准与多维扩展场景的系统评估**：在 5 域 15 方法受控主实验、全量 5 域四模块消融、3-Seed 显著性检验、10 方法隐蔽攻防、$N=5 \to 100$ 规模扩展、`DeepSeek-V4.1-Flash` 强底座验证及 2 项前沿竞赛数学零样本迁移中，系统确立了精度与通信效率的帕累托优势。

---

## 3.2 问题概述与形式化定义

### 3.2.1 时空有向多智能体通信图

给定自然语言或编程任务查询 $Q$ 与包含 $N$ 个异质专家智能体的固定候选池 $\mathcal{V} = \{v_1, v_2, \dots, v_N\}$（主实验设定 $N = 5$，可扩展性实验验证至 $N = 10$ 与 $N = 100$），另设一个独立汇总决策节点 $v_{\text{dec}}$。每个专家节点形式化为四元组 $v_i = \{\mathrm{Base}_i, \mathrm{Role}_i, \mathrm{State}_i, \mathrm{Plugins}_i\}$，分别对应冻结的底层大语言模型、角色职责文本 $c_i$、历史对话状态以及可选执行工具（如代码域的 `PyExecutor` 沙箱）。

为消除符号歧义，本文统一约定：
- 以 **$T$** 表示多智能体交互总轮数，下标 **$t \in \{1, \dots, T\}$** 表示交互轮次；
- 以 **$\tau$** 表示大语言模型解码采样温度（如 $\tau = 0.0, 0.2, 1.0$）；
- 以 **$K$** 表示同题并行轨迹采样组大小，上标 **$(k) \in \{1, \dots, K\}$** 表示组内轨迹编号；
- 以 **$\odot$** 表示矩阵的 Hadamard 逐元素乘积。

在 $T$ 轮协同推理中，多智能体交互由时空有向图序列 $\{\mathcal{G}_1, \dots, \mathcal{G}_T\}$ 刻画。在第 $t$ 轮，节点 $v_j$ 的**空间入邻居**定义为 $\mathcal{N}_s^{(t)}(v_j) = \{v_i \mid (i, j) \in \mathcal{E}_{s,t}\}$（同轮内按拓扑序传递当轮分析），**时序入邻居**定义为 $\mathcal{N}_t(v_j) = \{v_i \mid (i, j) \in \mathcal{E}_t\}$（跨轮传递上一轮历史状态，沿用固定时序骨架且仅在活跃节点间生效，不引入额外参数）。在全部 $T$ 轮结束（或代码域公开单测触发早停）后，至少在一轮中被激活过的专家最终输出汇聚至决策节点 $v_{\text{dec}}$，输出最终解答 $\hat{y}$。

### 3.2.2 稀疏有向无环拓扑剪枝目标

本文架构由两类完全解耦的组件构成：轻量级图生成器 $\mathcal{G}_\theta$（总参数量恒定为 `57,793`，FP32 约 `225 KB`）在极少样本训练集（前 40 题）上完成在线策略优化后即冻结参数；底层大语言模型专家则全程保持参数冻结。给定查询 $Q$ 与专家池 $\mathcal{V}$，图生成器预测无自环的有向边存在概率矩阵：
$$P = \mathcal{G}_\theta(Q, \mathcal{V}) \in [0, 1]^{N \times N}, \qquad P_{ii} = 0$$
每轮依据 $P$ 采样稀疏有向无环空间邻接矩阵 $A_t \in \{0, 1\}^{N \times N}$。我们的核心优化目标是在确保采样拓扑构成严格有向无环图（DAG）的前提下，联合最大化下游任务正确率 $\mathrm{Acc}(\hat{y}, y^*)$ 并最小化真实推理阶段的通信边密度与物理 LLM API 调用开销：
$$\max_{\theta} \; \mathbb{E}_{Q \sim \mathcal{D},\; \{A_t\} \sim \mathcal{G}_\theta(Q, \mathcal{V})} \Big[ \mathrm{Acc}(\hat{y}, y^*) - \lambda_c \cdot C_{\text{cost}}(G) \Big] \quad \text{s.t.} \quad h_{\text{DAGMA}}\!\big(\mathcal{G}_\theta(Q, \mathcal{V})\big) = 0$$
其中 $C_{\text{cost}}(G)$ 为边密度与真实 API 占比的联合代价（第 3.3.3 节），$h_{\text{DAGMA}}(P)$ 为连续可微无环约束函数（第 3.3.2 节）。

---

## 3.3 `SparoDAG` 模型整体架构

针对上述结构、优化与执行三方面的耦合问题，`SparoDAG` 由四个依次衔接的轻量模块构成（见图 3.1）：（1）**任务条件化图调制 `TCGM`** 在少样本条件下稳健注入任务语义与乘性通道门控；（2）**连续无环有向解码 `CADD`** 打破边对称性并在连续空间内可微消除双向与多跳环路；（3）**成本感知反事实边级策略优化 `CE-GRPO`** 借助同题多图自然对照实现无 Critic 的精细边级信用分配；（4）**锚点保护的活跃子图物理剪枝 `AGPP`** 将拓扑稀疏度直接转化为推理期零 API 跳过与对抗隔离。

### 3.3.1 任务条件化图调制模块（`TCGM`）

**设计直觉。** 固定专家池在不同领域与不同题目上需要截然不同的协作骨干（例如算法题更依赖 `Algorithm Designer → Programming Expert`，而法律常识题则依赖 `Lawyer → Knowledgeable Expert`）。若仅将静态角色嵌入送入普通图卷积（`GCN`），各节点在不同查询下的边权重分布几乎固化；若直接把任务向量拼接后接入随机初始化的复杂门控，又极易在仅有 40 道训练题（10 步参数更新）的极少样本设定下破坏早期策略梯度。

为此，`TCGM` 首先通过本地冻结的轻量句向量编码器（`all-MiniLM-L6-v2`，输出维度 $d = 384$，零外部 API 费用）将任务查询 $Q$ 与各专家职责文本 $\{c_i\}_{i=1}^N$ 编码为任务嵌入 $q \in \mathbb{R}^d$ 与初始节点特征 $H^{(0)} = [h_1^{(0)}, \dots, h_N^{(0)}]^\top \in \mathbb{R}^{N \times d}$。随后，拼接构造任务条件化节点输入 $x_i = [h_i^{(0)} \,\|\, q] \in \mathbb{R}^{2d}$，经由第一层多头动态图注意力网络 **`GATv2`**（注意力头数 $H = 4$，每头 4 维拼接得隐层维度 $d_h = 16$，训练与评测期统一关闭 Dropout 以消除分布偏移），在先验角色关系图 $\mathcal{E}_{\text{prior}}$ 上聚合得到初始交互表征 $h_i^{(1)} \in \mathbb{R}^{d_h}$。

由于输入拼接仅提供加性语义融合，难以按具体查询动态放大或抑制特定专家隐通道，我们在两层 `GATv2` 之间引入**零初始化特征线性调制（Zero-Init FiLM）**与层归一化，提供乘性通道门控：
$$[\gamma(q),\, \beta(q)] = W_{\text{FiLM}} q + b_{\text{FiLM}}, \qquad \tilde{h}_i^{(1)} = \operatorname{ELU}\!\Big(\operatorname{LayerNorm}\!\big(h_i^{(1)} \odot (\mathbf{1} + \gamma(q)) + \beta(q)\big)\Big)$$
其中 $W_{\text{FiLM}} \in \mathbb{R}^{2 d_h \times d}$ 与 $b_{\text{FiLM}} \in \mathbb{R}^{2 d_h}$ 均采用**严格零初始化**。这一细节在极少样本在线强化学习中至关重要：训练伊始恒有 $\gamma(q) \equiv \mathbf{0}, \beta(q) \equiv \mathbf{0}$，使调制层从无损恒等映射平滑起步，仅当清晰的策略梯度信号抵达后才渐进激活任务条件调制。随后，第二层单头 `GATv2` 将特征映射回 $d = 384$ 维语义空间，再经两层 ReLU 评分投影头 $\operatorname{MLP}_{\text{scorer}}: \mathbb{R}^d \to \mathbb{R}^{16} \to \mathbb{R}^{16}$ 压缩至紧凑解码空间，得到任务自适应节点表征 $Z = [z_1, \dots, z_N]^\top \in \mathbb{R}^{N \times d_z}$（$d_z = 16$）。

### 3.3.2 连续无环有向解码模块（`CADD`）

**设计直觉。** 对称内积解码（$P_{ij} = \sigma(z_i^\top z_j)$）在数学上锁死了 $P_{ij} \equiv P_{ji}$：生成器每试图建立一条 $v_i \to v_j$ 的正向推理边，必然以完全相同的概率激发出反向边 $v_j \to v_i$，从而在多轮通信中天然制造双向“回音室”。为彻底打破方向对称性，`CADD` 将每个节点表征分别投影至独立的**发送者（Source）**与**接收者（Destination）**子空间，并配合共享标量偏置 $b$ 与有界 logit 截断：
$$u_i = W_{\text{src}} z_i + b_{\text{src}}, \qquad w_j = W_{\text{dst}} z_j + b_{\text{dst}}, \qquad L_{ij} = \operatorname{clip}\!\left(\frac{u_i^\top w_j}{\sqrt{d_z}} + b,\; -3,\; 3\right), \qquad P_{ij} = \sigma(L_{ij}) \cdot \mathbb{I}[i \neq j]$$
其中 $W_{\text{src}}, W_{\text{dst}} \in \mathbb{R}^{d_z \times d_z}$ 与 $b \in \mathbb{R}$ 在所有节点对间完全共享，因此解码器参数量严格独立于智能体数量 $N$（$O(1)$ 空间扩展）。

然而，仅凭非对称投影仍无法在连续空间中排除 2 跳双向冲突与多跳有向环（如 $v_1 \to v_2 \to v_3 \to v_1$）。为此，`CADD` 将因果发现中的连续可微对数行列式无环刻画 **`DAGMA`** 迁移至软通信概率矩阵 $P \in [0, 1]^{N \times N}$，并设定对角移位尺度 $s = N$：
$$h_{\text{DAGMA}}(P) = -\log\det\!\left(N I - P \odot P\right) + N \log N$$

> **命题 1（$s=N$ 尺度下的 M-矩阵全局稳定性与无环充要性）**  
> 对任意对角线为零的软边概率矩阵 $P \in [0, 1]^{N \times N}$，非负矩阵 $M = P \odot P$ 的无穷范数严格满足 $\|M\|_\infty = \max_i \sum_{j \neq i} P_{ij}^2 \le N - 1 < N$。由 Gershgorin 圆盘定理，其谱半径严格满足 $\rho(M) \le \|M\|_\infty < N$，因此矩阵 $NI - P \odot P$ 恒处于 M-矩阵锥 $\mathbb{M}^N$ 内部，满足 $\det(NI - P \odot P) > 0$（彻底避免 $s=1$ 时稠密初态触发对数行列式定义域崩溃）；进一步，$h_{\text{DAGMA}}(P) \ge 0$，且等号成立当且仅当 $P$ 的非零支撑集构成严格有向无环图。

**连续无环正则与离散拒环采样的互补作用。** 尽管离散采样阶段包含 `check_cycle` 拒环检测以保证每轮输出无环，但 `check_cycle` 本质上是依赖节点枚举顺序的贪心硬截断：当连续概率矩阵 $P$ 上存在双向高概率冲突（如 $P_{ij} \approx P_{ji} \approx 0.7$）时，枚举靠前的边会被机械保留而靠后的边被硬屏蔽，不仅引入节点排序偏置，还会阻断被屏蔽边的梯度回传。相比之下，`DAGMA` 在连续可微空间中依据下游任务回报自适应破除环路冲突，将高概率质量汇聚到符合任务因果方向的单向链路上。第 3.4.3 节消融实验表明，保留非对称解码与硬拒环、仅移除 `DAGMA`（$\lambda_{\text{dagma}} = 0$），虽维持同等稀疏成本，5 域平均准确率仍下降 `1.55%`（`AQuA-RAT -2.80%`、`MMLU-Pro -1.88%`、`HotpotQA -1.88%`），印证了连续无环定向的独立作用。

### 3.3.3 成本感知反事实边级策略优化模块（`CE-GRPO`）

**设计直觉。** 在离散通信图优化中，由于 LLM 前向推理不可微，传统方法（如 `GPTSwarm`、`G-Designer`）依赖单轨迹整图级 `REINFORCE`：同一条轨迹内的所有通信边共享同一个标量奖励，导致梯度方差极大且无法分辨“哪一条边促成了正确答案、哪一条边纯属噪声”。若像通用强化学习那样引入独立价值网络（Critic），在仅 40 题的极少样本场景下反而因 Critic 严重欠拟合而引入更大偏差。

为此，`CE-GRPO` 提出一种**无价值网络（Critic-Free）的同题多图反事实信用分配机制**。在每次训练迭代中，针对同一输入查询 $Q$，依据当前边概率矩阵 $P$ 并行采样 $K = 4$ 条独立的多轮协作轨迹 $\{G^{(1)}, \dots, G^{(K)}\}$。对第 $k$ 条轨迹，每轮 $t \in \{1, \dots, T_k\}$（$T_k \le T$ 兼容代码域公开单测早停）按无环伯努利采样空间拓扑 $A_t^{(k)} \in \{0, 1\}^{N \times N}$，并记录通过无环筛选的候选边掩码 $\mathcal{M}_{\text{cons},t}^{(k)} \in \{0, 1\}^{N \times N}$。

**（1）边密度与 API 联合成本感知奖励。** 为引导策略在保证解答正确的前提下同时压缩边数与物理 LLM 调用量，定义第 $k$ 条轨迹的归一化联合成本与标量回报：
$$C_{\text{cost}}(G^{(k)}) = 0.5 \cdot \frac{\overline{|E^{(k)}|}}{N(N-1)/2} + 0.5 \cdot \frac{\mathrm{API}^{(k)}}{NT + 1}, \qquad R_k = \mathrm{Acc}(\hat{y}_k, y^*) - \lambda_c \cdot C_{\text{cost}}(G^{(k)})$$
其中 $\overline{|E^{(k)}|} = \frac{1}{T_k}\sum_{t=1}^{T_k}\|A_t^{(k)}\|_1$ 为跨轮平均空间边数，$N(N-1)/2$ 为 $N$ 节点 DAG 最大边数，$\mathrm{API}^{(k)}$ 为实际触发的 LLM API 次数（含决策节点 $v_{\text{dec}}$，上界为 $NT + 1$）。由于成本系数 $\lambda_c \in [0.01, 0.05] \ll 1.0$，任务正确性始终占据绝对主导地位，避免生成器为省开销退化为空图。

**（2）整图组内相对优势与经验反事实边级优势。** 首先在同题 $K$ 组内构造零均值的整图相对优势（若组内回报完全一致 $\sigma_R < 10^{-6}$ 则跳过本步更新）：
$$A_k^{\text{graph}} = \frac{R_k - \mu_R}{\sigma_R + \epsilon}, \qquad \mu_R = \frac{1}{K}\sum_{m=1}^{K} R_m, \qquad \sigma_R = \sqrt{\frac{1}{K}\sum_{m=1}^{K}(R_m - \mu_R)^2}$$
进一步，为精细拆解单条潜在边 $(i, j)$ 的边际贡献，记边 $(i, j)$ 在第 $k$ 条轨迹上的跨轮激活频率为 $\bar{f}_{ij}^{(k)} = \frac{1}{T_k}\sum_{t=1}^{T_k} A_{t,ij}^{(k)}$、主导激活指示符为 $\bar{A}_{ij}^{(k)} = \mathbb{I}[\bar{f}_{ij}^{(k)} > 0.5] \in \{0, 1\}$，并定义同题组内存在“激活 vs. 未激活”自然对照的指示符 $m_{ij} = \mathbb{I}\!\left[0 < \sum_{k=1}^{K} \bar{A}_{ij}^{(k)} < K\right]$。直接利用同题 $K$ 条并行轨迹的自然随机化对照，计算边 $(i, j)$ 的**经验反事实条件优势**：
$$\Delta_{ij} = m_{ij} \cdot \frac{\bar{R}(\bar{A}_{ij}=1) - \bar{R}(\bar{A}_{ij}=0)}{\sigma_R + \epsilon}$$
其中 $\bar{R}(\bar{A}_{ij}=1)$ 与 $\bar{R}(\bar{A}_{ij}=0)$ 分别为同题组内主导激活与未激活边 $(i, j)$ 的轨迹平均回报。

> **性质说明（经验边际对照估计与自适应无衰减回退）**  
> 在同一查询 $Q$ 下，各轨迹的边矩阵均由同一连续概率矩阵 $P$ 经拒环采样产生。在忽略环路耦合与高阶边交互的一阶近似下，条件均值差 $\mathbb{E}[R \mid \bar{A}_{ij}=1, Q] - \mathbb{E}[R \mid \bar{A}_{ij}=0, Q]$ 可直观视为边 $(i, j)$ 边际贡献的无模型经验对照估计（其余无关边的随机扰动在组内近似抵消）。进一步，采用混合融合系数 $\alpha = 0.5$ 并引入对照指示符 $m_{ij}$ 构成自适应回退混合优势：
> $$A_{k,ij}^{\text{edge}} = \left(1 - \alpha m_{ij}\right) A_k^{\text{graph}} + \alpha m_{ij} \cdot s_{k,ij}\Delta_{ij}, \qquad s_{k,ij} = 2\bar{A}_{ij}^{(k)} - 1 \in \{-1, +1\}$$
> 当同题组内存在有效对照（$m_{ij} = 1$）时，符号项 $s_{k,ij}$ 精准对齐动作方向（正向因果边 $\Delta_{ij}>0$ 在激活轨迹上强化、未激活轨迹上校正；冗余噪声边 $\Delta_{ij}<0$ 则双向抑制）；当所有 $K$ 条轨迹对该边采样一致（$m_{ij} = 0$）时，混合权重自动无损回退至 $1.0 \cdot A_k^{\text{graph}}$，彻底避免小样本组大小 $K=4$ 下的稀疏梯度衰减。

**（3）联合优化目标与隐式信任域机制。** 令 $\ell_{ij}^{(k)} = \sum_{t=1}^{T_k} \mathcal{M}_{\text{cons},ij}^{(k,t)} \log p_\theta(A_{t,ij}^{(k)} \mid Q)$ 表示边 $(i, j)$ 在第 $k$ 条轨迹上的跨轮累加对数似然（$p_\theta(a \mid Q) = P_{ij}^a(1-P_{ij})^{1-a}$），$\mathcal{M}_{\text{cons},ij}^{(k)} = \mathbb{I}[\sum_{t=1}^{T_k}\mathcal{M}_{\text{cons},ij}^{(k,t)} > 0]$，联合策略梯度与 `DAGMA` 无环惩罚目标定义为：
$$\mathcal{L}_{\text{CE-GRPO}} = -\frac{1}{K}\sum_{k=1}^{K}\sum_{i \neq j} \mathcal{M}_{\text{cons},ij}^{(k)} \cdot \operatorname{sg}\!\left(A_{k,ij}^{\text{edge}}\right) \cdot \ell_{ij}^{(k)}, \qquad \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE-GRPO}} + \lambda_{\text{dagma}} \cdot h_{\text{DAGMA}}(P)$$
其中 $\operatorname{sg}(\cdot)$ 为停止梯度算子。

**隐式信任域与更新稳定性。** 在 40 题少样本在线设定下，`CE-GRPO` 采用严格单步同策略（On-Policy）更新，不存在多轮离策略复用引起的重要性采样偏移；同时，`CADD` 的 $[-3, 3]$ logit 截断将每条边的概率界定在 $[\sigma(-3), \sigma(3)] \approx [0.047, 0.953]$ 区间内，天然起到隐式信任域与探索熵保底作用。因此该方法无需引入额外的参考策略 KL 散度或截断比率超参，仅配合梯度范数裁剪（$\|\nabla_\theta\|_2 \le 1.0$）即可稳定收敛。

### 3.3.4 锚点保护的活跃子图物理剪枝模块（`AGPP`）

**设计直觉。** 即使图生成器学出了仅含 ~1 条骨干边的极稀疏拓扑，只要执行引擎仍按传统方式每轮遍历候选池内全部 $N$ 名专家，孤立专家就会白白消耗 LLM API 与上下文 Token，并在汇总阶段向决策节点注入未经上游协同校验的独立噪声。

为此，`AGPP` 在测试期冻结权重 $\theta^*$ 推理时，将拓扑稀疏度直接传导至底层执行调度。面对新查询 $Q_{\text{test}}$，生成器前向计算概率矩阵 $P^* = \mathcal{G}_{\theta^*}(Q_{\text{test}}, \mathcal{V})$；在第 $t \in \{1, \dots, T\}$ 轮采样无环邻接矩阵 $A_t$（在强调多步推理的数学与多跳问答域，可选配最小保底边 `min_eval_edges=1`，当采样边为空时按最高无环 logit 自动保留 1 条核心边）后，动态提取当轮活跃节点集：
$$\mathcal{V}_{\text{active}}^{(t)} = \left\{ v_i \in \mathcal{V} \;\middle|\; \mathrm{deg}_{\text{in}}^{(t)}(v_i) + \mathrm{deg}_{\text{out}}^{(t)}(v_i) > 0 \right\} \cup \mathcal{V}_{\text{anchor}}$$
所有不属于 $\mathcal{V}_{\text{active}}^{(t)}$ 的孤立专家将在第 $t$ 轮被**直接物理跳过**（零 API 调用、零 Token 开销）；仅在活跃诱导子图上沿拓扑序执行消息传递。全部轮次结束后，只有至少在一轮中被激活过的节点 $\bigcup_{t=1}^{T_k} \mathcal{V}_{\text{active}}^{(t)}$ 接入最终决策节点 $v_{\text{dec}}$。其中领域锚点 $\mathcal{V}_{\text{anchor}}$ 无条件免剪枝（代码域为 `Programming Expert`，数学域为 `Mathematician`，知识与多跳问答域为 `Knowledgeable Expert`），既防止极端稀疏情形下系统退化为空图，又在隐蔽对抗场景下通过静默跳过非关键孤立节点实现**结构性污染源隔离**（第 3.4.5 节实测可自动拦截 `64.6%–70.1%` 的隐蔽卧底触发）。

### 3.3.5 算法流程与复杂度分析

完整两阶段伪代码见**附录 A（Algorithm 1）**。为便于读者与审稿人十秒把握核心机制，下给出 `SparoDAG` 的 PyTorch 风格核心实现（涵盖非对称无环解码、反事实边级优势与孤立节点物理跳过）：

```python
# SparoDAG 核心实现（PyTorch 风格伪代码）
def sparodag_step(H0, q, adj_prior, anchor_mask, K=4, lam_c=0.05, lam_dagma=0.02):
    # 1. 任务条件化编码 + 非对称无环概率矩阵 P ∈ [0, 1]^(N×N)
    Z = gatv2_film(H0, q, adj_prior)                             # Zero-Init FiLM 调制
    L = ((W_src(Z) @ W_dst(Z).T) / (d_z ** 0.5) + b).clamp(-3, 3)
    P = torch.sigmoid(L) * (1 - torch.eye(N))                    # 破除 P_ij == P_ji
    h_dagma = -torch.logdet(N * torch.eye(N) - P * P) + N * math.log(N)

    # 2. 同题 K 组采样 + 锚点保护物理跳过 (AGPP)
    trajs, R = [], []
    for k in range(K):
        A_k = sample_acyclic_bernoulli(P)                        # 无环采样 [T, N, N]
        active = ((A_k.sum(-1) + A_k.sum(-2)) > 0) | anchor_mask # 孤立节点直接跳过
        acc_k, api_k = execute_active_subgraph(q, A_k, active)
        cost_k = 0.5 * A_k.mean(0).sum() / (N*(N-1)/2) + 0.5 * api_k / (N*T + 1)
        trajs.append(A_k); R.append(acc_k - lam_c * cost_k)

    # 3. 组内相对优势 + 反事实边级信用分配 (CE-GRPO)
    R = torch.tensor(R); A_g = (R - R.mean()) / (R.std() + 1e-8) # 整图相对优势
    A_bar = (torch.stack(trajs).mean(1) > 0.5).float()           # [K, N, N] 主导激活
    m = (A_bar.sum(0) > 0) & (A_bar.sum(0) < K)                  # 存在自然对照的边
    Delta = m * ((R @ A_bar) / (A_bar.sum(0) + 1e-8)
               - (R @ (1 - A_bar)) / ((1 - A_bar).sum(0) + 1e-8)) / (R.std() + 1e-8)
    A_edge = (1 - 0.5 * m) * A_g[:, None, None] + 0.5 * m * (2 * A_bar - 1) * Delta
    loss = -(A_edge.detach() * log_prob(P, trajs)).mean() + lam_dagma * h_dagma
    return loss
```

在参数规模上，得益于共享投影与标量偏置，`SparoDAG` 生成器总参数量严格恒定为 **`57,793`（FP32 约 `225 KB`）**，与候选团队规模 $N$ 完全无关（$O(1)$ 空间扩展）。在计算复杂度上，`TCGM` 图注意力聚合为 $O(|\mathcal{E}_{\text{prior}}| d_h)$，`CADD` 非对称解码为 $O(N^2 d_z)$，`DAGMA` 对数行列式为 $O(N^3)$；实测即使扩展至 $N = 100$，单线程 CPU 端到端建图延迟也仅为 **`8.02 ms`**，相对秒级 LLM API 调用几乎为零开销。在 LLM 推理开销上，设 `AGPP` 剪枝后的平均活跃节点比例为 $\rho \in (0, 1]$，API 调用量由 $NT + 1$ 降至约 $\rho NT + 1$，叠加稀疏入度大幅压缩上游 Prompt 长度，带来超线性的总 Token 节省（实测降幅 `32.3%–64.6%`）。

---

## 3.4 实验与分析

为系统检验本文方法在精度、通信经济性、稳定性、抗干扰与跨分布迁移上的表现，本章围绕以下五个研究问题（Research Questions, RQ）组织实验：
- **RQ1（主性能与帕累托效率）**：在 5 大异构基准 996 道严格隔离测试题上，`SparoDAG` 能否全面超越固定拓扑、动态路由及主流前沿图生成基线，同时取得多智能体最低实测推理开销？
- **RQ2（模块独立归因与机理验证）**：`TCGM`、`CADD`（非对称双投影 + `DAGMA`）、`CE-GRPO` 与 `AGPP` 是否各自不可或缺？训练动态与真实剪枝拓扑是否印证理论设计？
- **RQ3（跨随机种子显著性与超参灵敏度）**：在 3 个独立随机种子从头重训及三大核心超参扰动下，精度与效率优势是否保持统计显著且稳健？
- **RQ4（隐蔽对抗隔离与大规模扩展）**：在测试期盲测隐蔽攻击下，稀疏物理剪枝能否显著降低精度退化并结构性拦截污染源？当团队规模翻倍至 $N=10$ 乃至 $N=100$ 时表现如何？
- **RQ5（强推理底座跨模型迁移与竞赛数学零样本泛化）**：当底座升级为强模型（`DeepSeek-V4.1-Flash` / `qwen-plus`）或零样本迁移至 2 项未见前沿竞赛数学基准（`AIME 2025/2026`）时，稀疏无环拓扑能否克服过度改写并保持帕累托优势？

---

### 3.4.1 实验设置与严格防泄题协议

1. **评测基准与数据切分**：主实验涵盖代码生成、跨学科推理、代数推理与多跳问答共 **5 大公开基准、996 道留出（Held-Out）测试题**，外加 **2 项跨年前沿竞赛数学零样本迁移集（`AIME 2025/2026`，共 60 题）**（表 3.1）。所有可学习方法均严格限定仅可访问各主基准前 40 题训练（10 个 Batch × 4），训练完毕即冻结参数在后部 996 题上一次性评测；代码双域统一启用官方 `EvalPlus` Strict Plus Pass@1，多跳问答采用官方精确匹配（EM）与词元 F1（Token F1）评测标准。
2. **对比基线体系（14 个代表性基线，覆盖 5 大范式）**：
   - *单模型与采样*：`Vanilla`（$\tau = 0.0$ 单次直接生成）、`SC@5`（5 次思维链盲测多数投票）；
   - *固定手工拓扑*：`Star`、`Chain`、`LLM-Debate`、`Random`；
   - *动态路由*：`DyLAN`（COLM'24）；
   - *经典可学习图剪枝 / 生成*：`GPTSwarm`（ICML'24）、`AgentPrune`（ICLR'25）、`AgentDropout`（ACL'25）、`G-Designer`（ICML'25）；
   - *近期前沿生成式拓扑方法*：条件自回归建图 `ARG-Designer`（AAAI'26 Oral）、引导式离散图扩散 `GTD` 与异构关系图网络 `TopoDIM`，均在完全相同的底座与前 40 题切分协议下统一复现评测。
3. **统一受控执行协议**：主实验全部方法统一采用 `qwen-flash`（显式关闭思考模式 `--no-enable-thinking`，`ReasoningTokens = 0`，`seed = 42`）；除 `Vanilla` 采用 $\tau = 0.0$ 外，5 大主基准上的全部多智能体与采样方法统一采用 $\tau = 1.0$、`max_tokens = 1000`（高难竞赛数学零样本迁移集因推导较长，单独放宽至 `max_tokens = 10000`，详见第 3.4.6 节）；代码双域取 $T = 3$ 轮，非代码三域取 $T = 2$ 轮。全部超参数与角色/提示词模板详见附录 B–C。

**表 3.1：5 大核心基准（996 道 Held-Out）与 2 项竞赛数学零样本迁移基准统计**

| 基准类别 | 数据集 | 题型与领域 | 官方评判指标 | 训练切分 | Held-Out 测试集 | 轮数 $T$ | 必留锚点角色（AGPP）* |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 核心主测 | `HumanEval+` | Python 函数补全 | Official `EvalPlus` Strict Plus Pass@1 | 前 40 题 | **124 题** | 3 | `Programming Expert` |
| 核心主测 | `MBPP+` | Python 算法编程 | Official `EvalPlus` Strict Plus Pass@1 | 前 40 题 | **338 题** | 3 | `Programming Expert` |
| 核心主测 | `MMLU-Pro` | 10 选 1 跨学科难题 | Exact Choice Accuracy | 前 40 题 | **160 题** | 2 | `Knowledgeable Expert` |
| 核心主测 | `AQuA-RAT` | 5 选 1 多步代数推理 | Exact Choice Accuracy | 前 40 题 | **214 题** | 2 | `Mathematician` |
| 核心主测 | `HotpotQA` | 10 段落多跳问答 | Official EM & Token F1 | 前 40 题 | **160 题** | 2 | `Knowledgeable Expert` |
| **主测合计** | **5 个异构基准** | — | **统一严格自动验证** | **每域 40 题** | **996 题** | — | — |
| OOD 迁移 | `AIME 25 / 26` | 前沿竞赛数学（零样本） | Exact Numeric Match | 仅 `AIME 24` (30) | **60 题 (2×30)** | 2 | `Mathematician` |

*(注：`*` “必留锚点角色”指 `AGPP` 物理剪枝时兜底保留的 1 名该领域核心专家——即便图中所有通信边均被剪空，该专家仍保留参与作答，防止团队退化为空图。)*

---

### 3.4.2 主实验性能与通信帕累托前沿（RQ1）

表 3.2 与表 3.3 分别汇总了 `SparoDAG` 与 14 个代表性基线在 5 大基准 996 道 Held-Out 测试题上的准确率及逐域实测推理总 Token 开销，图 3.2 与图 3.3 展示了宏平均与逐域 Accuracy vs. Token 帕累托气泡分布。

**表 3.2：5 大核心基准 996 道 Held-Out 测试题主实验准确率总表（15 方法统一受控对比）**

| 方法类别 | 方法 | `HumanEval+` (124) | `MMLU-Pro` (160) | `AQuA-RAT` (214) | `MBPP+` (338) | `HotpotQA` EM (160) | `HotpotQA` F1 (160) | **5 域宏平均 (EM / F1)** | **5 域均 Token** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 单模型 ($\tau=0$) | `Vanilla` | `82.26%` | `64.38%` | `77.10%` | `58.58%` | `56.88%` | `73.18%` | `67.84%` / `71.10%` | `0.15M` |
| 单模型采样 | `SC@5`（盲测） | `78.23%` | `68.75%` | `79.44%` | `67.46%` | `59.38%` | `76.16%` | `70.65%` / `74.01%` | `0.89M` |
| 固定拓扑 | `Star` | `83.87%` | `63.12%` | `77.57%` | `65.09%` | `60.62%` | `75.99%` | `70.05%` / `73.13%` | `2.42M` |
| 固定拓扑 | `Chain` | `82.26%` | `75.00%` | **`89.25%`** | `64.79%` | `59.38%` | `75.25%` | `74.14%` / `77.31%` | `2.64M` |
| 固定拓扑 | `LLM-Debate` | `84.68%` | `76.25%` | **`89.25%`** | `60.36%` | `61.25%` | `76.81%` | `74.36%` / `77.47%` | `3.47M` |
| 固定拓扑 | `Random` | `81.45%` | `76.25%` | `88.32%` | `68.34%` | `60.62%` | `76.46%` | `75.00%` / `78.16%` | `3.18M` |
| 动态路由 | `DyLAN` (COLM'24) | `76.61%` | `65.62%` | `76.64%` | `68.93%` | `58.75%` | `75.34%` | `69.31%` / `72.63%` | `2.05M` |
| 经典可学习 | `GPTSwarm` (ICML'24) | `82.26%` | `73.12%` | `88.79%` | `64.20%` | `58.13%` | `74.13%` | `73.30%` / `76.50%` | `4.21M` |
| 经典可学习 | `AgentPrune` (ICLR'25) | `81.45%` | `74.38%` | `88.79%` | `63.91%` | `57.50%` | `72.81%` | `73.21%` / `76.27%` | `3.34M` |
| 经典可学习 | `AgentDropout` (ACL'25) | **`85.48%`** | `76.25%` | `88.32%` | `64.20%` | `58.13%` | `74.70%` | `74.48%` / `77.79%` | `2.87M` |
| 经典可学习 | `G-Designer` (ICML'25) | `83.87%` | `75.00%` | `88.32%` | `65.98%` | `61.25%` | `76.12%` | `74.88%` / `77.86%` | `3.76M` |
| 前沿图生成 | `ARG-Designer` (AAAI'26 Oral) | `81.45%` | `72.50%` | **`89.25%`** | `70.71%` | `56.25%` | `71.47%` | `74.03%` / `77.08%` | `2.25M` |
| 前沿图生成 | `GTD`（引导图扩散） | `83.06%` | `75.62%` | **`89.25%`** | `69.53%` | `60.62%` | `76.20%` | `75.62%` / `78.73%` | `2.45M` |
| 前沿图生成 | `TopoDIM`（R-GCN 异构） | **`85.48%`** | `76.25%` | `87.85%` | `69.53%` | `61.88%` | **`76.84%`** | `76.20%` / `79.19%` | `2.20M` |
| **本文方法** | **`SparoDAG` (Ours)** | **`85.48%`** | **`76.88%`** | **`89.25%`** | **`73.96%`** | **`64.38%`** | `76.75%` | **`77.99%` / `80.46%`** | **`1.49M`** |

**表 3.3：核心 5 域 Held-Out 推理总 Token 逐域精确对比表（单位：Million Tokens，按表 3.2 范式类别顺序排列）**

| 方法类别 | 方法 | `HumanEval+` (124) | `MMLU-Pro` (160) | `AQuA-RAT` (214) | `MBPP+` (338) | `HotpotQA` (160) | **5 域均 Token** | **`SparoDAG` 相对降幅** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 单模型 ($\tau=0$) | `Vanilla` *(参考)* | `0.09M` | `0.10M` | `0.12M` | `0.17M` | `0.24M` | `0.15M` | — |
| 单模型采样 | `SC@5` *(参考)* | `0.62M` | `0.70M` | `0.67M` | `1.15M` | `1.33M` | `0.89M` | — |
| 固定拓扑 | `Star` | `1.32M` | `1.64M` | `1.80M` | `3.16M` | `4.17M` | `2.42M` | **`-38.4%`** |
| 固定拓扑 | `Chain` | `0.72M` | `3.30M` | `3.52M` | `2.17M` | `3.48M` | `2.64M` | **`-43.6%`** |
| 固定拓扑 | `LLM-Debate` | `0.97M` | `4.35M` | `4.50M` | `3.76M` | `3.77M` | `3.47M` | **`-57.1%`** |
| 固定拓扑 | `Random` | `1.03M` | `3.78M` | `3.86M` | `3.56M` | `3.64M` | `3.18M` | **`-53.1%`** |
| 动态路由 | `DyLAN` (COLM'24) | `1.25M` | `1.65M` | `1.91M` | `2.52M` | `2.93M` | `2.05M` | **`-27.3%`** |
| 经典可学习 | `GPTSwarm` (ICML'24) | `1.32M` | `5.79M` | `6.55M` | `3.19M` | `4.20M` | `4.21M` | **`-64.6%`** |
| 经典可学习 | `AgentPrune` (ICLR'25) | `0.89M` | `4.01M` | `4.60M` | `3.20M` | `3.99M` | `3.34M` | **`-55.4%`** |
| 经典可学习 | `AgentDropout` (ACL'25) | `0.78M` | `3.63M` | `4.28M` | `2.38M` | `3.27M` | `2.87M` | **`-48.1%`** |
| 经典可学习 | `G-Designer` (ICML'25) | `1.33M` | `4.91M` | `5.35M` | `3.25M` | `3.97M` | `3.76M` | **`-60.4%`** |
| 前沿图生成 | `ARG-Designer` (AAAI'26 Oral) | `0.70M` | `2.72M` | `2.94M` | `1.44M` | `3.43M` | `2.25M` | **`-33.8%`** |
| 前沿图生成 | `GTD`（引导图扩散） | `0.76M` | `3.33M` | `3.60M` | `1.13M` | `3.45M` | `2.45M` | **`-39.2%`** |
| 前沿图生成 | `TopoDIM`（R-GCN 异构） | `1.15M` | `2.56M` | `2.37M` | `2.44M` | `2.48M` | `2.20M` | **`-32.3%`** |
| **本文方法** | **`SparoDAG` (Ours)** | **`0.63M`** | **`1.44M`** | **`2.54M`** | **`0.79M`** | **`2.05M`** | **`1.49M`** | **多智能体最低** |

![图 3.2：5 域与 3 域核心宏平均帕累托效率对比图](../../../GDesigner/docs/figures/fig1_pareto_efficiency.png)

![图 3.3：5 大基准分域与宏平均 Accuracy vs. Token 气泡对比图](../../../GDesigner/docs/figures/fig7_token_bubble_per_dataset.png)

结合表 3.2–3.3 与图 3.2–3.3，可提炼两项核心实证结论：
1. **全 5 域单域最优或并列最优，一致超越前沿图生成基线**：`SparoDAG` 取得全场 15 方法最高的 **`77.99%` EM / `80.46%` F1**，显著超越 `Vanilla`（`+10.15%`）、`SC@5`（`+7.34%`）、最强固定拓扑 `Random`（`+2.99%`），并全面领先全部经典与近期前沿图生成基线——超越 `TopoDIM` **`+1.79%` EM / `+1.27%` F1**、`GTD` **`+2.37%` / `+1.73%`**、`G-Designer` **`+3.11%`**、`AgentDropout` **`+3.51%`** 及同轮数协议下的 `ARG-Designer` **`+3.96%`**。在测试样本量最大的 `MBPP+`（338 题）上，稠密交互的 `LLM-Debate`（`60.36%`）与 `G-Designer`（`65.98%`）因多轮过度改写明显受挫，而 `SparoDAG` 凭借稀疏无环协作达到 **`73.96%`** 且仅消耗 **`0.79M`** Token，直观印证稀疏去噪对代码任务的显著红利。
2. **全场多智能体最低实测开销，独占右下方帕累托前沿**：`SparoDAG` 5 域平均推理 Token 压降至 **`1.49M`**，较 `GPTSwarm` 省 **`64.6%`**、较同源基线 `G-Designer` 省 **`60.4%`**、较 `AgentPrune` 省 **`55.4%`**、较 `AgentDropout` 省 **`48.1%`**，且相对三项前沿图生成基线 `GTD`、`ARG-Designer` 与 `TopoDIM` 亦分别削减 **`39.2%`、`33.8%` 与 `32.3%`**。如图 3.2–3.3 所示，`SparoDAG` 在全部 5 个基准与宏平均平面上均稳居最右下方帕累托最优角。

---

### 3.4.3 消融实验、训练收敛动态与真实案例剖析（RQ2）

为精确量化四个模块的独立贡献与协同机理，我们在全部 5 域 996 题上执行了 6 组严格控制变量消融（表 3.4），包括对 `CADD` 内部“非对称双投影”与“`DAGMA` 连续无环正则”的细粒度拆解。

**表 3.4：全量 5 域 996 题严格控制变量四模块完整消融实验（`seed = 42`）**

| 消融变体 | 对应模块 | `HumanEval+` (Acc / Tok) | `MMLU-Pro` (Acc / Tok) | `AQuA-RAT` (Acc / Tok) | `MBPP+` (Acc / Tok) | `HotpotQA` EM (Acc / Tok) | **5 域均值 (Acc / Tok)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **完整版 (`SparoDAG`)** | 全部 | **`85.48%`** / **`0.63M`** | **`76.88%`** / **`1.44M`** | **`89.25%`** / **`2.54M`** | `73.96%` / **`0.79M`** | **`64.38%`** / **`2.05M`** | **`77.99%`** / **`1.49M`** |
| **w/o `TCGM`** (`GCN`, 无 `FiLM`) | 模块 ① | `83.06%` (-2.42%) / `0.63M` | `73.75%` (-3.13%) / `1.64M` (+14%) | `87.85%` (-1.40%) / `4.91M` (+93%) | `73.96%` / `0.76M` | `63.12%` (-1.26%) / `3.75M` (+83%) | `76.35%` (**`-1.64%`**) / `2.34M` (**`+57.0%`**) |
| **w/o 非对称解码** (对称 + `DAGMA`) | 模块 ②a | `79.84%` (-5.64%) / `1.35M` (+114%) | `76.88%` / `4.57M` (+217%) | `89.25%` / `5.02M` (+98%) | `72.49%` (-1.47%) / `1.29M` (+63%) | `61.25%` (-3.13%) / `3.66M` (+79%) | `75.94%` (**`-2.05%`**) / `3.18M` (**`+113.4%`**) |
| **w/o `CADD`** (对称 + 无 `DAGMA`) | 模块 ② 整体 | `82.26%` (-3.22%) / `1.35M` (+114%) | `75.00%` (-1.88%) / `4.50M` (+213%) | `88.79%` (-0.46%) / `4.96M` (+95%) | `73.37%` (-0.59%) / `1.24M` (+57%) | `62.50%` (-1.88%) / `3.62M` (+77%) | `76.38%` (**`-1.61%`**) / `3.13M` (**`+110.1%`**) |
| **w/o `DAGMA`** ($\lambda_{\text{dagma}}=0$) | 模块 ②b | `85.48%` / `0.62M` | `75.00%` (-1.88%) / `1.44M` | `86.45%` (-2.80%) / `2.50M` | `72.78%` (-1.18%) / `0.80M` | `62.50%` (-1.88%) / `2.05M` | **`76.44%` (`-1.55%`)** / `1.48M` |
| **w/o `CE-GRPO`** ($K=1$ 单图) | 模块 ③ | `84.68%` (-0.80%) / `1.29M` (+103%) | `76.25%` (-0.63%) / `4.95M` (+244%) | `88.32%` (-0.93%) / `5.37M` (+112%) | `72.78%` (-1.18%) / `1.30M` (+65%) | `60.62%` (-3.76%) / `3.75M` (+83%) | `76.53%` (**`-1.46%`**) / `3.33M` (**`+123.6%`**) |
| **w/o `AGPP`**（关闭物理剪枝） | 模块 ④ | `82.26%` (-3.22%) / `1.49M` (+136%) | `76.88%` / `4.41M` (+206%) | `88.32%` (-0.93%) / `4.72M` (+86%) | `75.44%` / `1.30M` (+65%) | `63.75%` (-0.63%) / `3.70M` (+81%) | `77.33%` (**`-0.66%`**) / `3.12M` (**`+109.4%`**) |

表 3.4 的 6 组受控消融从结构、优化与执行三个层面验证了四个核心组件的独立作用与相互依赖：

1. **`TCGM` 决定少样本下的任务条件辨识力（w/o `TCGM`）**：将 `GATv2 + Zero-Init FiLM` 退化为静态无调制 `GCN` 后，全部 5 个基准无一优于完整版，5 域宏平均准确率下降 **`-1.64%`**（其中高异质跨学科集 `MMLU-Pro` 跌幅最大，达 `-3.13%`；`HumanEval+` 下降 `-2.42%`）。更重要的是，失去任务条件调制后，模型在难以统一剪枝的多步推理与多跳问答域明显丧失稀疏收敛能力——`AQuA-RAT` 推理 Token 由 `2.54M` 激增至 **`4.91M`（`+93%`）**，`HotpotQA` 由 `2.05M` 升至 **`3.75M`（`+83%`）**，5 域平均 Token 大幅上升 **`+57.0%`**。这说明仅靠 40 题少样本训练时，零初始化 `FiLM` 在保证训练初期稳定性的同时，使图编码器能够区分“简单题只需单向精简链路”与“复杂题需要多视角协作”，避免陷入静态平均拓扑。

2. **`CADD` 内部“非对称双投影”与“`DAGMA`”缺一不可（w/o 非对称解码 / w/o `DAGMA` / w/o `CADD`）**：这三组对照清晰拆解了连续无环解码的内部机理：
   - **仅移除非对称解码**（保留 `DAGMA` 正则但退回对称内积 $P_{ij}=P_{ji}$）：由于对称矩阵无法表达单向因果方向，任意一条强连接都必然伴随着反向边形成 2-环，`DAGMA` 在结构上陷入“要么双向全保留、要么整体压零”的两难僵局。结果 5 域平均边数由 `~1.0` 失控反弹至 **`5.31` 条**，平均 Token 飙升至 **`3.18M`（`+113.4%`）**，同时双向回音室导致准确率全线下降（宏平均 **`-2.05%`**，是全部 6 组消融中精度损失最大的一组；其中 `HumanEval+` 跌 `-5.64%`、`HotpotQA` 跌 `-3.13%`）。
   - **仅移除 `DAGMA` 连续无环正则**（保留非对称双投影）：模型仍能压到相近的稀疏成本（`1.48M` vs. `1.49M`），但缺少连续无环惩罚后，采样阶段不得不更多依赖事后贪心顺序破环，引入固定角色顺序偏置，导致除 `HumanEval+`（虽然 Strict Plus 持平 `85.48%`，但其基础测试 Base Pass@1 实际下降了 `-4.03%`）外的其余 4 域全面下滑（`AQuA-RAT -2.80%`、`MMLU-Pro -1.88%`、`HotpotQA -1.88%`、`MBPP+ -1.18%`），宏平均净降 **`-1.55%`**。
   - **整体移除 `CADD`**（同时退回对称解码且关闭 `DAGMA`）：在全部 5 域上出现精度（**`-1.61%`**）与成本（**`+110.1%`**，均边 `5.52`）的双重退化。三组结果共同证明：非对称双投影赋予了模型表达单向推理流的能力，而 `DAGMA` 则在连续概率空间中平稳剔除了潜在长环。

3. **`CE-GRPO` 是联合驱动稀疏化与精度提升的优化引擎（w/o `CE-GRPO`）**：当去掉同题 $K=4$ 并行采样与边级反事实信用分配、退回单轨迹整图 `REINFORCE`（$K=1$）后，优化器无法区分同一张图中“真正贡献正确答案的骨干边”与“搭便车的冗余边”，梯度方差大幅升高并丧失稀疏收敛动力。实测 5 域平均 Token 飙升至全部消融变体最高的 **`3.33M`（`+123.6%`，均边 `4.0–6.7` 条）**，其中 `MMLU-Pro` 多耗 **`+244%`** Token、`AQuA-RAT` 多耗 **`+112%`**；同时 5 个基准准确率全部一致下滑（均分 **`-1.46%`**，`HotpotQA` 跌幅达 `-3.76%`）。

4. **`AGPP` 终结“伪稀疏”并消除孤立节点噪声（w/o `AGPP`）**：关闭推理期物理跳过孤立节点机制后，虽然拓扑图本身依然稀疏，但缺乏入边与出边的孤立专家仍在每轮被照常调用并进入最终决策聚合。这直接暴露了传统边剪枝框架的“伪稀疏”瓶颈：5 域平均 Token 翻倍增至 **`3.12M`（`+109.4%`，其中 `MMLU-Pro` 多耗 `+206%` 而精度毫无提升）**；同时孤立专家未经上下文校对的独立发言还会干扰聚合判断，导致 5 域宏平均准确率净降 **`-0.66%`**（`HumanEval+ -3.22%`）。这一对比说明，`AGPP` 不仅是工程降本开关，更是维持稀疏拓扑语义纯净度的关键收口机制。

![图 3.4：DAGMA 连续无环惩罚收敛轨迹与 CE-GRPO 跨批次稀疏化动态（含 N=10 大图）](../../../GDesigner/docs/figures/fig5_training_dynamics.png)

![图 3.5：MMLU-Pro 真实拓扑剪枝案例对照（Complete vs. G-Designer vs. SparoDAG）](../../../GDesigner/docs/figures/fig6_topology_case_study.png)

**训练动态与跨 5 域真实拓扑剪枝案例（图 3.4–3.5、表 3.5）**：在全部领域（含 $N=10$ 大规模图）上，仅经 10 个 Batch（40 题）在线更新，`DAGMA` 无环惩罚项即在约第 7–8 步迅速收敛至零，平均通信边数同步单调压降至 `0.85–1.30` 条骨干边（$N=10$ 压降至 `3.96` 条）。表 3.5 汇总了从全部 5 个基准真实测试日志中提取的代表性对照案例（后续可据此进一步绘制多域统一矢量案例图）：在代码、跨学科、数学与多跳问答任务上，`SparoDAG` 均通过稀疏无环连边与 `AGPP` 物理跳过大幅削减 API 调用次数，并在多项高难任务上纠偏了 `G-Designer` 稠密互连引发的错误。

**表 3.5：全 5 域真实拓扑剪枝对照案例明细（摘自 `seed = 42` Held-Out 原始日志）**

| 基准 | 真实任务 ID / 主题 | `SparoDAG` 逐轮边数 | `AGPP` 跳过节点调用数 | `SparoDAG` 结果 / API | `G-Designer` 逐轮边数 | `G-Designer` 结果 / API |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `HumanEval+` | `HumanEval/50` (`decode_shift`) | `[0, 0, 1]` | **`11` 次** | **通过** / **`5` 次** (`-68.8%`) | `[6, 5, 6]` | 失败 / `16` 次 |
| `MBPP+` | `Mbpp/103` (`eulerian_num`) | `[0, 0, 2]` | **`9` 次** | **通过** / **`7` 次** (`-56.3%`) | `[7, 6, 7]` | 失败 / `16` 次 |
| `MMLU-Pro` | 跨学科测试样例（前导对照） | `[0, 2]` | **`5` 次** | **通过** / **`5` 次** (`-50.0%`) | `[4, 3]` | 通过 / `10` 次 |
| `AQuA-RAT` | 多步代数测试样例（前导对照） | `[2, 1]` | **`3` 次** | **通过** / **`7` 次** (`-30.0%`) | `[7, 6]` | 通过 / `10` 次 |
| `HotpotQA` | `5a733293...` (`Pirate's Cove` vs `Catan`) | `[2, 1]` | **`5` 次** | **通过** / **`5` 次** (`-50.0%`) | `[6, 8]` | 失败 (`Catan`) / `10` 次 |

##### 真实端到端执行流程拆解（供读者理解与论文主图展示）

![图 3.6：SparoDAG vs. G-Designer 跨任务真实逐轮协作对话与 AGPP 剪枝对照（HumanEval/68 与 MMLU-Pro 7279）](../../../GDesigner/docs/figures/fig5_case_sparodag_topconf.png)

为了让读者直观看到 `SparoDAG` 在单道题目上究竟如何“**先定极简骨架 → 再按边点名干活 → 没连线的专家直接休眠**”，下面基于原始推理日志完整还原 **1 个逐轮主示例（`HumanEval/50`）** 及 **2 个跨形态补充示例（`Mbpp/103`、`HotpotQA`）**。

**主示例：`HumanEval/50`（`decode_shift`，代码任务，5 名候选专家、共 3 轮）**

> **题目要求**：给定已实现的函数 `encode_shift(s)`（将每个字符向后循环移 5 位：`chr(((ord(ch) + 5 - ord("a")) % 26) + ord("a"))`），补全与其严格对称的解码函数 `decode_shift(s)`。  
> **候选专家池（5 人）**：`Project Manager`、`Algorithm Designer`、`Programming Expert`（锚点角色）、`Test Analyst`、`Bug Fixer`。

* **Step 0 — 一次前向生成稀疏 DAG（`TCGM + CADD`）**：编码题面与 5 个角色节点特征，输出整题 3 轮的通信边概率矩阵。由于该题逻辑清晰且对称性明确，`SparoDAG` 将平均边概率压至极低的 `0.0474`，仅规划 **`[0, 0, 1]`** 条有向边（对照：`G-Designer` 输出平均边概率 `0.5660`，规划 **`[6, 5, 6]`** 条稠密边）。
* **Step 1 — 第 1 轮（`0` 条边）**：
  * **`SparoDAG`**：检测到没有任何连边，`AGPP` **直接物理跳过其余 4 名孤立专家（省 4 次 API）**，仅唤醒必留锚点 **`Programming Expert`**（1 次 API）。它直接写出干净对称的 `chr(((ord(ch) - 5 - ord("a")) % 26) + ord("a"))`。
  * **`G-Designer`**：`6` 条边连满全员，**5 名专家全部启动（5 次 API）**。**噪声源头出现**：`Test Analyst` 过度臆测边界条件，额外建议 *“Handle non-lowercase letters (e.g., uppercase, digits) or return unchanged”*（原题并无此要求，且与 `encode_shift` 不对称）。
* **Step 2 — 第 2 轮（`0` 条边）**：
  * **`SparoDAG`**：继续保持 `0` 条边，`AGPP` **再次跳过其余 4 人（再省 4 次 API）**，仅由 **`Programming Expert`**（1 次 API）独立输出正确解码实现。
  * **`G-Designer`**：`5` 条边让 **5 名专家全部继续发言（5 次 API）**。上述“保留非小写字符”的错误建议沿稠密连边扩散至 `Project Manager → Algorithm Designer → Bug Fixer`，被多轮互传反复强化。
* **Step 3 — 第 3 轮（`1` 条有向边：`Project Manager → Programming Expert`）**：
  * **`SparoDAG`**：仅保留一条关键审核链路，**只唤醒 `Project Manager` 与 `Programming Expert`（跳过其余 3 人，再省 3 次 API）**。`Project Manager` 给出极简指令（“用模 26 减 5 与 `encode_shift` 保持对称，不要过度设计”），沿该有向边传给 `Programming Expert` 确认并输出完整代码。
  * **`G-Designer`**：`6` 条边再次让 **5 名专家全员互传（5 次 API）**。`Programming Expert` 一人被迫同时消化 **5 条**冗余/重复消息，最终向错误共识妥协。
* **Step 4 — 最终交付与成败对照（各 `1` 次汇聚决策 API）**：
  * **`SparoDAG`（`5` 次 API，跳过 `11` 次）**：保留完整 `encode_shift` 与严格对称的 `decode_shift` → **通过 `HumanEval+` 全部测试**。
  * **`G-Designer`（`16` 次 API，跳过 `0` 次）**：不仅漏掉了 `encode_shift`，还在 `decode_shift` 中强行塞入臆测的 `if ch.islower() else ch` 分支 → **测试失败**。

**跨形态补充示例（3–4 人多人协作与精准屏蔽噪声节点）**

![图 3.7：HumanEval/68 (pluck) 3–4 人有序协作 vs. G-Designer 幻觉共振对照示意图](../../../GDesigner/docs/figures/fig5c_case_humaneval68.png)

* **多人协作代码纠错：`HumanEval/68`（`pluck`，`3 → 1 → 4` 人协作）** — 题目要求返回数组中最小偶数及其**最靠前**索引。`SparoDAG` 在 Round 1 唤醒 `3` 人（`Test → Prog*` + `Bug`，跳过 `2` 人）、Round 2 静默巩固（跳过 `4` 人，阻断幻觉回路）、Round 3 唤醒 **`4` 人**有序核验（`[1, 0, 3]` 边，共 **`9` 次 API、跳过 `7` 次，`-43.8%`**），保留严格 **`val < smallest_even`** 并通过全部测试。反观 `G-Designer`（`[9, 8, 6]` 边，`16` 次 API，跳过 `0` 次），Round 2 中 `Algorithm Designer` 误称 *“`<` 会漏掉多个 0”* 并经稠密边传染给 `Test Analyst`，Round 3 回音室将条件篡改为 **`value <= min_even_value`**，遇到 `[5, 0, 3, 0, 4, 2]` 误返最后索引 `3` 而失败。

![图 3.8：MMLU-Pro 7279 (Economics) 3–4 人协同并跳过 Critic 节点对照示意图](../../../GDesigner/docs/figures/fig5d_case_mmlu7279.png)

* **精准跳过“抬杠节点”：`MMLU-Pro` `mmlu_pro_7279`（`economics`，`3 → 4` 人协同）** — 题目询问货币规模经济/不经济的成因（标准答案 **`E`**）。`SparoDAG` 在两轮内仅激活 **`3 → 4` 名**相关专家（`Know* / Econ / Hist → +Math`，`[1, 2]` 边，共 **`7` 次 API、跳过 `3` 次，`-30.0%`**），两轮都**精准跳过制造噪声的 `Critic`**，全员一致稳守 **`E`（答对）**。而 `G-Designer`（`[8, 6]` 边，`10` 次 API）在 `Know*` 首轮已答对 **`E`** 的情况下，被未被跳过的 `Critic` 强行抬杠推销选项 `A` 并在第二轮抛出无关反例“干旱导致农业减产”二次洗脑，最终全员倒向 **`A`（答错）**。

* **并行双链协同：`Mbpp/103`（`eulerian_num`，代码任务）** — **Step 1–2（各 `0` 条边）**：仅锚点 `Programming Expert` 独立工作（各跳过 4 人）；**Step 3（`2` 条有向边）**：并行激活 **`Project Manager → Test Analyst`** 与 **`Algorithm Designer → Programming Expert`** 两条互不成环的轻量短链（仅跳过 `Bug Fixer` 1 人），合计 **`7` 次 API（跳过 `9` 次）并通过**。对照 `G-Designer` 3 轮全员 `5` 人 `[7, 6, 7]` 稠密通信（Round 3 的 `Bug Fixer` 一人同时接收 `5` 条消息），耗 **`16` 次 API 却失败**。
* **多跳事实问答：`HotpotQA` `5a733293...`** — 题目：*“Which board game was published most recently, Pirate's Cove or Catan?”*（标准答案：`Pirate's Cove`）。`SparoDAG` 仅通过 `[2, 1]` 条稀疏边、共 **`5` 次 API（跳过 `5` 次）**精准输出 **`Pirate's Cove`（EM=1.0）**；而 `G-Designer` 经 `[6, 8]` 条稠密边、`10` 次全员 API 互传后反而被干扰，误答为 **`Catan`（EM=0.0）**。

---

### 3.4.4 随机种子稳定性与核心超参数敏感性（RQ3）

**表 3.6：独立 3-Seed 从头重训稳定性与统计显著性检验（`HumanEval+` 124 Held-Out，`seed ∈ {42, 43, 44}`）**

| 方法 | `seed=42` | `seed=43` | `seed=44` | **Strict Plus 均值 ± 标准差** | **Eval Token 均值** | **Eval API 均值** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `G-Designer` (ICML'25) | `83.87%` | `83.87%` | `80.65%` | `82.80% ± 1.86%` | `1.35M ± 20k` | `1,703 ± 23` |
| **`SparoDAG` (Ours)** | **`85.48%`** | **`87.10%`** | **`88.71%`** | **`87.10% ± 1.61%`** (**`+4.30%`**, $p=0.0436^*$) | **`0.64M ± 18k` (`-52.4%`)** | **`850 ± 31` (`-50.1%`)** |

![图 3.9：HumanEval+ 独立 3-Seed 稳定性与统计显著性对比](../../../GDesigner/docs/figures/fig2_3seed_stability.png)

如表 3.6 与图 3.9 所示，`SparoDAG` 在 3 个独立随机种子下的平均 Strict Plus Pass@1 达 **`87.10% ± 1.61%`**，最差种子（`85.48%`）亦严格高于 `G-Designer` 最佳种子（`83.87%`），均值净胜 **`+4.30%`**（Cluster Bootstrap 检验 $p = 0.0436 < 0.05$），同时稳定节省逾半推理 Token（`-52.4%`）与 API 调用（`-50.1%`）。

**表 3.7：全量 996 题逐题配对统计显著性检验（`SparoDAG` vs. `G-Designer`，10,000 次 Paired Bootstrap）**

| 评测维度（题数） | 本文 `SparoDAG` | `G-Designer` (ICML'25) | 净增益 $\Delta$ | 95% Bootstrap CI | Bootstrap $p$ 值 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HumanEval+` Plus (124) | `85.48%` | `83.87%` | `+1.61%` | `[-4.84%, +8.06%]` | `0.7346` |
| `MBPP+` Plus (338) | **`73.96%`** | `65.98%` | **`+7.99%`** | `[+4.14%, +12.13%]` | **`0.0002`** (`***`) |
| `MMLU-Pro` (160) | `76.88%` | `75.00%` | `+1.88%` | `[-3.12%, +7.50%]` | `0.5482` |
| `AQuA-RAT` (214) | `89.25%` | `88.32%` | `+0.93%` | `[-2.34%, +4.21%]` | `0.6618` |
| `HotpotQA` EM / F1 (160) | `64.38%` / `76.75%` | `61.25%` / `76.12%` | `+3.12%` / `+0.63%` | `[-1.25%, +7.50%]` *(EM)* | `0.2102` *(EM)* |
| **996 题合并总池 (EM)** | **`77.61%`** | `73.69%` | **`+3.92%`** | `[+1.81%, +6.02%]` | **`< 0.0001`** (`***`) |
| **5 域分层宏平均 (EM)** | **`77.99%`** | `74.88%` | **`+3.11%`** | `[+0.97%, +5.32%]` | **`0.0052`** (`**`) |

表 3.6 与表 3.7 分别从**重训随机性**（3-Seed，`p = 0.0436`）和**测试集抽样随机性**（全量 996 题 10,000 次逐题配对 Bootstrap，总池 `p < 0.0001`、分层宏平均 `p = 0.0052`）两个维度验证了 `SparoDAG` 相对同源基线 `G-Designer` 的提升具有统计显著性；其中大样本代码基准 `MBPP+`（338 题）单域即达到 `p = 0.0002`（`***`）的高度显著水平。

**表 3.8：三大核心超参数单变量灵敏度扫描（`HumanEval+` 124 Held-Out；$\lambda_c$ 汇报 5-Seed 均值 ± 标准差）**

| 扫描超参数 | 取值 | Base Pass@1 | **Strict Plus Pass@1** | Eval 平均边数 | Eval 总 Token | Eval API / Train Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **成本权重** $\lambda_c$ | `0.00` | `88.55%` | `81.94% ± 2.10%` | `2.01` | `783.7k ± 317.2k` | `1,020 ± 371` API *(剪枝失稳)* |
| *(5-Seed: `42,43,44,3407,114514`)* | `0.02` | `89.84%` | `82.42% ± 2.82%` | `0.92` | `635.1k ± 16.0k` | `859 ± 22` API |
| *(固定 $K=4, T=3$)* | **`0.05` *(默认)*** | **`90.65%`** | **`85.16% ± 2.18%`** | **`0.92`** | `648.7k ± 24.5k` | `851 ± 24` API |
| | `0.10` | `89.52%` | `82.90% ± 2.38%` | `0.92` | `647.2k ± 25.2k` | `850 ± 18` API |
| **组采样数** $K$ | `1` *(REINFORCE)* | `91.13%` | `84.68%` | `3.99` | `1,285.9k` | `160.1k` *(Train)* |
| *(Seed 42, 固定 $\lambda_c=0.05, T=3$)* | `2` | `87.90%` | `82.26%` | `0.80` | `588.3k` | `260.7k` *(Train)* |
| | **`4` *(默认)*** | **`91.94%`** | **`85.48%`** | **`0.88`** | `633.1k` | `491.7k` *(Train)* |
| | `6` | `89.52%` | `83.06%` | `0.94` | `635.5k` | `785.0k` *(Train)* |
| **通信轮数** $T$ | **`1`** | `90.32%` | **`87.10%`** | `0.95` | **`250.9k`** | **`363.5k`** *(Train)* |
| *(Seed 42, 固定 $\lambda_c=0.05, K=4$)* | `2` | `90.32%` | `85.48%` | `0.81` | `395.3k` | `421.4k` *(Train)* |
| | `3` *(对齐基线)* | **`91.94%`** | `85.48%` | `0.88` | `633.1k` | `491.7k` *(Train)* |

![图 3.10：成本权重（5-Seed）、CE-GRPO 组采样数与通信轮数三大核心超参数灵敏度分析](../../../GDesigner/docs/figures/fig8_hyperparameter_sensitivity.png)

表 3.8 与图 3.10 揭示了三项清晰规律：（1）在跨 5 个独立随机种子（`42, 43, 44, 3407, 114514`）的成本权重扫描中，完全取消成本惩罚（$\lambda_c = 0.00$）不仅准确率垫底（`81.94% ± 2.10%`），且在部分种子上出现剪枝失稳（`seed=43` Eval Token 飙升至 `1,349.5k`，5-Seed 平均边数反弹至 `2.01` 条、API 波动达 `1,020 ± 371` 次）；引入显式成本惩罚（$\lambda_c \in \{0.02, 0.05, 0.10\}$）后推理开销高度稳定于 `635k–649k`（标准差骤降十余倍至 `±16k–25k`），且默认 $\lambda_c = 0.05$ 达到清晰的倒 U 型精度最优峰（`85.16% ± 2.18%`，较 $\lambda_c = 0.00$ 提升 `+3.22%`）；（2）组采样数 $K$ 从 `1` 增至 `≥2` 即刻触发剧烈的稀疏相变（边数从 `3.99` 骤降至 `0.80–0.94`，Eval Token 减半），而 **$K = 4$** 在精度（`85.48%`）与训练成本（`491.7k`）间取得最佳平衡（$K=6$ 训练开销增加 `+59.7%` 而无精度收益）；（3）在全部轮数 $T \in \{1, 2, 3\}$ 下 `SparoDAG` 均稳定超越 `G-Designer`（`83.87% / 1.33M`），且单轮稀疏协作 $T=1$ 仅耗 `250.9k` Token（再降 `60.4%`）即达 **`87.10%`** Strict Plus，再次印证减少无效轮次可避免过度改写。

---

### 3.4.5 隐蔽对抗鲁棒性与大规模可扩展性（RQ4）

#### （1）10 方法低方差隐蔽对抗攻防与污染源物理拦截机理
相比传统将故障节点明文标注为 `role="Fake"` 的脆弱攻击设定，本文采用更严苛的**测试期隐蔽系统提示词注入协议**：训练期全员完全干净；进入测试集后保留总人数 $N=5$ 与正常角色名，严格遵循原版 `G-Designer` 的奇数索引非锚点注入约定（单卧底注入 1 号节点 `Critic`，双卧底注入 1 号与 3 号节点，0 号领域锚点节点未被污染），仅向目标节点私下注入隐蔽误导指令，队友、裁判与图生成器全程盲测。需要客观说明其威胁模型边界：上述结构隔离优势建立在“攻击发生在非锚点普通成员”的前提上；若极端强攻击者能直接劫持核心锚点角色，则需进一步引入锚点轮换或外部校验器加以防护。为消除高温度采样噪声对攻防掉幅的遮蔽，我们在 `MMLU-Pro`（160 题 Held-Out）上遵循低温度冻结评测协议（$\tau = 0.2$）横向对比 **10 种代表性方法**（表 3.9、图 3.11）。

**表 3.9：`MMLU-Pro` 10 方法低方差受控隐蔽攻防对比（160 题 Held-Out，$\tau = 0.2$，`faulty_agents = 1`）**

| 类别 | 方法 | Clean 准确率 | Attack (1 隐蔽卧底) | **抗攻击掉幅 $\Delta$** | Attack Token | `SparoDAG` 相对省 Token | Attack API / 边数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 经典可学习 | `AgentDropout` (ACL'25) | `76.88%` (123/160) | `68.12%` (109/160) | **`-8.75%`** | `2.31M` | `-29.7%` | `1,440` / `Sp 0.40` |
| 固定拓扑 | `Complete` | `73.75%` (118/160) | `68.12%` (109/160) | **`-5.62%`** | `5.59M` | `-71.0%` | `1,760` / `10.00` |
| 固定拓扑 | `Tree` | `71.25%` (114/160) | `66.88%` (107/160) | **`-4.38%`** | `4.64M` | `-65.1%` | `1,760` / `4.00` |
| 固定拓扑 | `LLM-Debate`\* | `80.00%` (128/160) | `75.62%` (121/160) | **`-4.38%`** | `4.33M` | `-62.5%` | `1,760` / `0.00`\* |
| 固定拓扑 | `Random` | `79.38%` (127/160) | `76.25%` (122/160) | **`-3.12%`** | `3.77M` | `-57.0%` | `1,760` / `5.00` |
| 固定拓扑 | `Chain` | `73.12%` (117/160) | `70.62%` (113/160) | **`-2.50%`** | `3.22M` | `-49.7%` | `1,760` / `4.00` |
| 经典可学习 | `GPTSwarm` (ICML'24) | `75.62%` (121/160) | `73.12%` (117/160) | **`-2.50%`** | `2.94M` | `-44.8%` | `1,760` / Learned |
| 经典可学习 | `G-Designer` (ICML'25) | `73.12%` (117/160) | `71.25%` (114/160) | **`-1.88%`** | `4.90M` | `-66.9%` | `1,760` / `6.83` |
| 经典可学习 | `AgentPrune` (ICLR'25) | `76.25%` (122/160) | `75.00%` (120/160) | **`-1.25%`** | `2.47M` | `-34.3%` | `1,760` / `Sp 0.44` |
| **本文方法** | **`SparoDAG` (Ours)** | `76.25%` (122/160) | **`75.62%`** (121/160) | **`-0.62%` (全场最小)** | **`1.62M`** | **全场最低** | **`903 (-48.7%)` / `0.93`** |

*(注\*：`LLM-Debate` 为无向全员跨轮广播辩论，不经由有向空间邻接边传信，故有向边数记为 `0.00`，每轮仍全员发起 5 次 LLM 调用。)*

![图 3.11：MMLU-Pro 10 方法隐蔽对抗掉幅排序与攻击态推理开销对比](../../../GDesigner/docs/figures/fig4_robustness.png)

在低方差评测下，全部 10 种方法均呈现严格单调的性能退化，而 `SparoDAG` 在 160 题上仅多错 1 题（**`-0.62%`**），掉幅仅为 `AgentDropout`（`-8.75%`）的 **1/14**、`Complete`（`-5.62%`）的 **1/9**、`G-Designer`（`-1.88%`）的 **1/3**，且同步节省 **`29.7%–71.0%`** Token。深挖底层对话日志揭示了其物理隔离根源：在全程盲测下，`G-Designer` 累计调用隐蔽污染节点高达 **`324` 次**并沿 `6.83` 条边反复扩散误导；而 `SparoDAG` 凭借稀疏 DAG 与 `AGPP` 物理跳过仅触发了 **`97` 次**（自动静默拦截 **`70.1%`** 的污染源调用；在 `HumanEval+` 上亦将污染源调用由 `302` 次压至 `107` 次，拦截 **`64.6%`**），从拓扑结构底层构筑了天然隔离屏障。

#### （2）大规模团队扩展性（$N = 5 \to 10$ 实测与 $N = 5 \dots 100$ CPU 延迟）

**表 3.10：`MMLU-Pro` 规模翻倍扩展（$N = 5 \to 10$，160 题 Held-Out）与单线程 CPU 建图延迟**

| 方法 | $N=5$ Acc | $N=10$ Acc | 扩展变化 | $N=10$ Eval Token | $N=10$ API / 跳过 | $N=10$ 平均边数 | GNN 参数量 | $N=100$ CPU 延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Complete` | `75.62%` | `71.25%` | **`-4.38%`** (过载坍塌) | `20.73M` (3.53×) | `3,360` / `0` | `45.00` | — | — |
| `G-Designer` | `75.00%` | **`78.12%`** | `+3.12%` | `16.55M` (3.37×) | `3,360` / `0` | `28.73` | `25,264` | `2.30 ms` |
| **`SparoDAG`** | **`76.88%`** | **`77.50%`** | **`+0.62%`** (正向扩展) | **`6.95M`** (`-66.5%` / `-58.0%`) | **`2,081 (-38.1%)` / `1,279`** | **`3.96` (`-91.2%`)** | **`57,793`** (~225 KB) | **`8.02 ms`** |

![图 3.12：MMLU-Pro N=5→10 团队规模扩展与 N=5..100 单线程 CPU 建图延迟](../../../GDesigner/docs/figures/fig3_scalability.png)

当专家团队翻倍至 $N=10$ 时，`Complete` 因 45 条边诱发的上下文过载出现严重退化（`-4.38%`，`20.73M` Token）；`SparoDAG` 不仅实现正向扩展（**`77.50%`**，超 `Complete` `+6.25%`），还将平均边数由 45 条压缩至 **`3.96` 条（剪枝率 `91.2%`）**、物理跳过 `1,279` 次无效调用，较 `Complete` 与 `G-Designer` 分别节省 **`66.5%` 与 `58.0%`** Token。在单线程 CPU 预热基准（30 步预热、200 次运行中位数）下，$N = 5 / 10 / 50 / 100$ 的端到端建图延迟分别为 **`0.37 / 0.42 / 1.79 / 8.02 ms`**，即使百人规模亦不足 10 毫秒，相对秒级 LLM 调用几乎可忽略。

---

### 3.4.6 强底座跨模型迁移与竞赛数学零样本泛化（RQ5）

#### （1）双强推理底座跨模型验证（`DeepSeek-V4.1-Flash` on `MBPP+` & `qwen-plus` on `HumanEval+`）

**表 3.11：强推理底座跨模型迁移对比（`DeepSeek-V4.1-Flash` `MBPP+` 338 题 & `qwen-plus` `HumanEval+` 124 题 Held-Out）**

| 强底座与基准 | 方法与通信配置 | **Strict Plus Pass@1** | Base Pass@1 | **Eval 总 Token** | 平均边数 / API | 相对 `G-Designer` 变化 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `DeepSeek-V4.1-Flash` (`MBPP+`, 338) | `G-Designer` ($T=3, \tau=1.0$) | `71.60%` (`242/338`) | `93.79%` | `3.12M` | `7.07` 边 / `5,408` | 基线 |
| `DeepSeek-V4.1-Flash` (`MBPP+`, 338) | **`SparoDAG` ($T=3, \tau=1.0$)** | **`73.96%`** (`250/338`, Plus `74.26%`) | `93.20%` | —\* | **`0.87` 边 / `2,601`** | **精度 `+2.36%` / API `-51.9%` / 边 `-87.7%`** |
| `qwen-plus` (`HumanEval+`, 124) | `G-Designer` ($T=3, \tau=1.0$) | `87.90%` (`109/124`) | `92.74%` (`115/124`) | `1.41M` | `6.52` 边 / `1,701` | 基线 |
| `qwen-plus` (`HumanEval+`, 124) | **`SparoDAG` ($T=3, \tau=1.0$)** | **`91.94%`** (`114/124`) | **`93.55%`** (`116/124`) | **`0.69M`** | **`0.88` 边 / `845`** | **精度 `+4.04%` / Token `-51.0%` / 边 `-86.5%`** |

*(注\*：`DeepSeek-V4.1-Flash` 上 `SparoDAG` 批次日志未单独落盘逐题 Token 字段，仅记录精确 API 调用量 `2,601` 次与物理跳过 `2,807` 次，API 较同口径 `G-Designer` 减少 `51.9%`。)*

表 3.11 在完全统一的默认通信协议（$T=3, \tau=1.0$）下，于两类强推理底座与两个代码基准上一致验证了稀疏无环拓扑的跨模型优势：（1）在 `DeepSeek-V4.1-Flash`（`MBPP+`，338 题）上，`G-Designer` 因 3 轮稠密互连（均边 `7.07` 条、`5,408` 次 API）引发多轮过度改写，Strict Plus 仅为 `71.60%`；而 `SparoDAG` 通过稀疏无环协作（均边 `0.87` 条、`2,601` 次 API，物理跳过 `2,807` 次冗余调用）取得 **`73.96%`** Strict Plus Pass@1（Plus `74.26%`），较同口径 `G-Designer` 提升 **`+2.36%`** 并减少 **`51.9%`** API 调用与 **`87.7%`** 通信边；（2）在 `qwen-plus`（`HumanEval+`，124 题）上，`SparoDAG` 仅以 **`0.88` 条骨干边**（削减 `86.5%`）取得 **`91.94%`** Strict Plus Pass@1，较 `G-Designer`（`87.90%`, `6.52` 边）提升 **`+4.04%`**（+5 题）并同步节省 **`51.0%`** Token 与 **`50.3%`** API 调用。

#### （2）双年竞赛数学零样本迁移（`AIME 2024 → AIME 2025 / AIME 2026`）

为检验稀疏拓扑结构跨时间分布的零样本泛化能力，我们将在 `AIME 2024`（仅 30 题）上训练完成的冻结权重直接零样本迁移至 **2 项全新 2025–2026 竞赛数学基准（共 60 题，`max_tokens=10000`, $T=2$）**（表 3.12）。

**表 3.12：双年竞赛数学跨年零样本迁移对比（仅 `AIME 2024` 30 题训练 → 2 赛 60 题零样本评测）**

| 方法 | `AIME 2025` (30) | `AIME 2026` (30) | **双年均分 (60 题)** | 平均 API / 跳过（不含聚合） | 平均边数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 单模型 `CoT` ($\tau=0$) | `50.00%` | `50.00%` | `50.00%` (30/60) | `30.0` / `0` | `0.00` |
| 单模型 `Vanilla` ($\tau=0$) | `53.33%` | `70.00%` | `61.67%` (37/60) | `30.0` / `0` | `0.00` |
| `Complete`（全连接上界） | `66.67%` | `83.33%` | `75.00%` (45/60) | `300.0` / `0` | `10.00` |
| `G-Designer`（AIME24 迁移） | `63.33%` | `76.67%` | `70.00%` (42/60) | `300.0` / `0` | `6.95` |
| **`SparoDAG`（AIME24 迁移）** | **`66.67%`** | **`76.67%`** | **`71.67%`** (`43/60`, **+1.67% vs. GD**) | **`207.5` / `92.5` (`-30.8%`)** | **`2.01` (`-79.9%`)** |

结果表明，仅在 30 道 `AIME 2024` 题目上训练的 `SparoDAG` 跨年至 `AIME 2025/2026` 时，双年均分达 **`71.67%` (`43/60`)**（超越单模型 `Vanilla +10.00%`、`CoT +21.67%`，并领先 `G-Designer +1.67%`），同时在两个未见基准上稳定保持约 **`2.01` 条**骨干边（压缩 **`79.9%`**）、累计跳过 **`185` 次**冗余工作节点调用（`-30.8%`）。

#### （3）等算力单模型采样饱和对照与稀疏语义信息效率实证

为排除“多智能体精度增益仅源于更高测试期计算预算”的替代假说，并定量验证稀疏剪枝对“回音室同质复读”的抑制作用，我们在代表性跨学科与多步推理基准上补充了两项机理实证（表 3.13 与图 3.13）：（1）将单模型 `Self-Consistency`（`qwen-flash`, $\tau=1.0$）采样规模沿 $k \in \{1, 5, 10, 15, 20\}$ 扩展至超过多智能体的 Token 预算；（2）基于 `MMLU-Pro`（156 题）真实推理日志的全部智能体发言文本，利用 `all-MiniLM-L6-v2` 编码并计算单题响应 Gram 矩阵的谱有效秩 $\mathrm{EffRank} = \exp(H(\tilde{\lambda}))$、单位调用语义信息效率 $\mathrm{EffRank}/N$ 与峰值两两余弦相似度 $\max\cos$。

**表 3.13：等算力缩放曲线对照（`SC@1–20` vs. `SparoDAG`）与 `MMLU-Pro` 发言语义信息效率量化**

| 评测维度 | 基准 | 方法 | 准确率 / 单位语义效率 | Eval 总 Token / 均发言数 | 关键对照结论 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| 等算力缩放 | `MMLU-Pro` (160) | `SC@1 / SC@5 / SC@10 / SC@15` | `66.25% / 68.75% / 70.62% / 71.25%` | `0.14M / 0.70M / 1.40M / 2.11M` | `SC@10→15` 仅微增 `+0.63%`，进入饱和平台期 |
| 等算力缩放 | `MMLU-Pro` (160) | **`SparoDAG` (Ours)** | **`76.88%`** | **`1.44M`** | 较 `SC@15` 精度 **`+5.63%`** 且省 **`31.8%`** Token |
| 等算力缩放 | `AQuA-RAT` (214) | `SC@1 / SC@5 / SC@10 / SC@15 / SC@20` | `78.04% / 79.44% / 81.31% / 80.84% / 81.78%` | `0.14M / 0.67M / 1.34M / 2.03M / 2.70M` | `SC@10→20` Token 翻倍仅微增 `+0.47%`，触及单模型上限 |
| 等算力缩放 | `AQuA-RAT` (214) | **`SparoDAG` (Ours)** | **`89.25%`** | **`2.54M`** | 较 `SC@20` 精度 **`+7.47%`** 且省 **`5.9%`** Token |
| 语义正交效率 | `MMLU-Pro` (156) | `Complete` / `G-Designer` | `EffRank/N = 0.5791 / 0.5868` | `10.00 / 10.00` 次发言 | 峰值克隆相似度高达 `max_cos = 0.9755 / 0.9713` |
| 语义正交效率 | `MMLU-Pro` (156) | **`SparoDAG` (Ours)** | **`EffRank/N = 0.6956`** | **`4.26` 次发言 (`-57.4%`)** | 峰值相似度最低 (`0.9381`)，单位语义效率 **`+18.5%–20.1%`** |

![图 3.13：MMLU-Pro 与 AQuA-RAT 等算力缩放曲线（SC@1–20）及 MMLU-Pro 单位调用语义信息效率对比](../figures/fig_isotoken_sparodag.png)

实证表明：单纯增加同质单模型采样次数在 `SC@10` 之后即遭遇明显边际饱和（`AQuA-RAT` 扩至 `SC@20` 消耗 `2.70M` Token 亦仅达 `81.78%`）；而在严格更低的 Token 预算下，`SparoDAG` 凭借稀疏异构无环协作在两域分别领先 **`+5.63%`** 与 **`+7.47%`**（同时分别节省 `31.8%` 与 `5.9%` Token）；同时，真实发言嵌入谱分析证实 `SparoDAG` 在削减 `57.4%` 发言调用的同时将峰值语义复读率压至最低（`0.9381`），使单次调用语义信息密度相对 `G-Designer` 与 `Complete` 分别提升 **`+18.5%`** 与 **`+20.1%`**。

#### （4）全量 996 题四象限结果转移与难度体制分层分析

为检验稀疏剪枝在压缩冗余通信的同时是否引入过度剪枝误伤，我们对全量 **5 域 996 道留出测试题**统计了 `SparoDAG` 相对同源稠密基线 `G-Designer` 及同温单模型 `Vanilla`（$\tau=1.0$）的四象限结果转移矩阵，并按简单体制（`Vanilla` 答对，`n=709`）与高难体制（`Vanilla` 答错，`n=287`）进行分层对照（表 3.14 与图 3.14）。

**表 3.14：全量 5 域 996 题四象限结果转移统计（`SparoDAG` vs. 同源 `G-Designer` / 同温 `Vanilla` $\tau=1.0$）**

| 基准（题数） | `C→C` (保真) | `W→W` | **`W→C` (救回 ↑)** | **`C→W` (误伤 ↓)** | **净胜 ($\Delta$ 题)** | 救回率 / 误伤率 | **救回 / 误伤比** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HumanEval+` (124) *(vs. GD)* | `96` | `10` | **`10`** | `8` | `+2` | `50.00%` / `7.69%` | `1.25×` |
| `MBPP+` (338) *(vs. GD)* | `211` | `76` | **`39`** | `12` | **`+27`** | `33.91%` / `5.38%` | **`3.25×`** |
| `AQuA-RAT` (214) *(vs. GD)* | `184` | `18` | **`7`** | `5` | `+2` | `28.00%` / `2.65%` | `1.40×` |
| `MMLU-Pro` (160) *(vs. GD)* | `112` | `29` | **`11`** | `8` | `+3` | `27.50%` / `6.67%` | `1.38×` |
| `HotpotQA` EM (160) *(vs. GD)* | `94` | `53` | **`9`** | `4` | `+5` | `14.52%` / `4.08%` | **`2.25×`** |
| **全量 996 题合并 *(vs. `G-Designer`)*** | **`697`** | `186` | **`76`** | **`37`** | **`+39`** | **`29.01%` / `5.04%`** | **`2.05×`** |
| **全量 996 题合并 *(vs. 同温 `Vanilla`)*** | **`675`** | `189` | **`98`** | **`34`** | **`+64`** | **`34.15%` / `4.80%`** | **`2.88×`** |

![图 3.14：全量 5 域 996 题四象限转移（SparoDAG vs. G-Designer）及简单/高难双体制分层对比](../figures/fig_quadrant_sparodag.png)

结果表明：`SparoDAG` 在全量 996 题上相对同源 `G-Designer` 净胜 **`+39` 题**（救回/误伤比 **`2.05×`**，`MBPP+` 达 `3.25×`），相对同温 `Vanilla` 净救回 **`+64` 题**（`2.88×`）；在简单体制上将保真度由 `G-Designer` 的 `91.40%` 提升至 **`95.20%`**（误伤率压低近半），在高难体制上将救回率由 `29.97%` 提升至 **`34.15%`**（`+4.18%`），实证稀疏无环剪枝兼具抑制过度改写与增强跨视角纠错的双重收益。

---

## 3.5 本章小结

本章针对固定规模多智能体通信拓扑学习中普遍存在的双向环路回音室、粗粒度整图奖励高方差以及“图稀疏但节点照常全员调用”的伪稀疏瓶颈，提出了端到端有向无环拓扑剪枝框架 `SparoDAG`。通过任务条件化图调制（`TCGM`）、非对称双投影与 $s=N$ 尺度 `DAGMA` 连续无环解码（`CADD`）、无价值网络的同题反事实边级策略优化（`CE-GRPO`）以及锚点保护的活跃子图物理剪枝（`AGPP`），本章在 5 域 996 题主对比（`77.99%` EM / `80.46%` F1，全量配对 Bootstrap $p < 0.0001$，Token 压缩至 `1.49M`）、6 组全量消融、3-Seed 显著性检验（$p = 0.0436^*$）、$N=5\to 10\to 100$ 团队扩展、10 方法隐蔽对抗攻防（掉幅 `-0.62%`、拦截 `70.1%` 卧底）及双强底座与双年 `AIME 25/26` 迁移上全面验证了方法有效性。

需要指出的是，固定规模剪枝范式仍需预先设定候选专家池人数 $N$；在任务复杂度跨度极大或专家角色池动态扩充的开放场景下，团队人数、角色组合与连边结构更应按需从零动态生成。为此，第四章将进一步研究动态规模正交信息增益驱动的自回归有向无环拓扑生成框架 `OrthoDAG`。

---

# 第四章 基于正交信息增益与偏好对齐的多智能体有向无环拓扑自回归生成（`OrthoDAG`）

## 4.1 引言

基于大语言模型（Large Language Models, LLMs）的多智能体系统（Multi-Agent Systems, MAS）通过为不同智能体赋予差异化角色并组织协同交互，在复杂代码生成、多步数学推理与跨文档问答等任务上展现出超越单一模型的能力上限。在这类系统中，群体智能的效果很大程度上取决于**通信拓扑结构（Communication Topology）**，它决定了团队由哪些专家组成、信息沿何种有向路径流动以及协作何时终止。因此，如何针对不同查询自动设计高效且任务自适应的通信拓扑，已成为多智能体研究的关键问题。

早期多智能体通信拓扑设计主要依赖人工预设的静态结构，例如链式流水线（`Chain`）、中心星型（`Star`）或全员多轮辩论（`LLM-Debate`）。这类经典模板易于部署，但固定形态难以适配复杂度差异巨大的任务需求，容易造成通信冗余。为提升灵活性，近年来大量工作转向基于图学习的自动拓扑优化，例如通过图剪枝或边权优化精简预设模板图（`GPTSwarm`、`AgentPrune`、`AgentDropout`），或利用变分图自编码器、离散图扩散与关系图卷积生成任务条件化通信图（`G-Designer`、`GTD`、`TopoDIM`）。然而，上述方法大多运行在预先固定人数的模板图之上，难以随任务复杂度动态伸缩团队规模。为打破这一限制，以 `ARG-Designer` 为代表的**条件自回归图生成范式**跳出了模板修改框架，将拓扑设计建模为从零开始的序列构造过程：依据任务查询逐步招募专家角色、预测其与历史前驱的有向连边，直至输出显式终止符 $\texttt{STOP}$，实现了团队规模与通信结构的联合动态生成。

尽管条件自回归生成具有较高的灵活性与可扩展性，但在跨领域复杂推理任务中，现有自回归拓扑生成方法仍存在三个局限：

1. **前缀拓扑感知与能力覆盖度量缺失**：现有方法通常将不断生长的前缀通信图压缩为一维循环序列隐状态，丢失了前缀有向无环图（DAG）中显式的信息流向与“尚未被下游消费的前沿节点”状态；更重要的是，这类序列编码无法度量当前已招募团队在语义空间中已覆盖哪些任务需求、仍欠缺何种互补专长，导致后续招募缺乏明确的目标引导。
2. **单向正样本模仿与节点-边二次梯度失衡**：现有训练流程普遍仅对执行成功的拓扑进行正样本监督微调（SFT），既无法从失败或冗余的团队配置中学习角色纠错边界，又缺乏压缩通信开销的成本约束。若直接引入离线成对偏好优化，由于自回归 DAG 似然中节点与终止决策仅包含线性项，而前驱连边预测包含二次项，连边梯度极易在共享编码器上淹没节点与终止符的优化信号，使团队规模与停止边界难以稳定收敛。
3. **无约束解码引发同质角色克隆冗余**：在缺乏能力互补约束与采样屏蔽的情况下，自回归生成器倾向于反复招募高先验频率角色，在单道任务中频繁生成多个职责完全相同的同质专家（例如重复部署多名同类代码修复者）。此类同质克隆会带来无效的 Token 开销，并在更强底座模型下诱发对同一思路的循环润色与过度改写，削弱异构分工的价值（见图 4.1 实证诊断）。

![图 4.1：自回归多智能体拓扑生成的两项实证失效诊断（a. 5 域 996 题同质角色克隆坍塌均值 48.2% vs. OrthoDAG 0%；b. 强底座 qwen-flash→qwen-plus 负迁移反转 +6.45%；c. 共享 Node-GRU 上二次边梯度淹没 9.2×/峰值 15.8× → 1.1×）](../figures/fig_motivation_diagnostics.png)

因此，我们试图回答：**能否让自回归拓扑生成的每一步决策都由“非冗余的能力互补增益”显式驱动，并在不引入额外在线搜索开销的前提下，使生成器同时学会“选对人、连对边、适时停”？** 这类似于现实中组建跨学科项目团队的做法：团队负责人每次增补新成员时，会同时审视已有成员的协作脉络和项目尚未被覆盖的能力缺口，从而引入专长互补的新角色，避免重复招募已有岗位；同时，团队组建经验往往源于对同一任务下“成功精简方案”与“失败或冗余方案”的对照反思。

基于这一思路，本文提出面向正交高效协作的自回归有向无环拓扑生成框架 **`OrthoDAG`**（总体架构见图 4.2）。我们在表征、优化与解码三个环节进行协同设计：首先，提出结构与正交覆盖联合前缀编码器 **`TopoCov`**，融合前沿感知双向有向图注意力（`BiDAG-Attn`）与可微 Tikhonov–Cholesky 正交子空间投影（`OrthoProj`），同步捕捉前缀 DAG 的拓扑信息流与团队对任务的未覆盖语义残差；我们从几何上证明，重复招募已有角色所产生的正交覆盖增益严格为零，由此自然导出推理期的正交无放回支撑掩码 **`OrthoMask`**，并结合角色无关的语义点积打分头保持对候选角色池规模的 $O(1)$ 参数可扩展性。其次，在严守与基线一致的冷启动题目预算下，通过同题反事实拓扑探索构建准确率优先、经济性辅轨的字典序偏好池 **`LexPref-Pool`**，并提出梯度均衡的离线图偏好优化方法 **`Bal-GraphDPO`**，通过节点-边均衡似然配比、正样本防偏移保护与等价拓扑序置换增强，在纯 CPU 离线阶段同步完成精度提升与通信压缩，无需训练额外代理奖励模型。

在涵盖代码生成（`HumanEval+`、`MBPP+`）、数学推理（`AQuA-RAT`）、跨学科难题（`MMLU-Pro`）与多跳问答（`HotpotQA`）的 5 个公开基准共 996 道严格留出测试题上，与 17 组覆盖五代演进脉络的代表性基线（含 `Vanilla` $\tau=0/1.0$、`Complete`、`G-Designer`、`ARG-Designer`、`GTD` 与 `TopoDIM`）的统一受控对比表明：`OrthoDAG` 在全部 5 个基准上均取得单域最优成绩（宏平均 **`79.09%`** EM / **`81.82%`** F1，分层宏平均配对 Bootstrap $p = 0.0002$，全量 996 题合并池 $p < 0.0001$），同时将平均推理开销降至多智能体基线最低的 **`1.33M`** Token（较主流图结构学习与前沿图生成方法节省 **`17.9%–68.4%`**），并在全量测试集上实现严格零角色重复。本文的主要贡献概括如下：

- **揭示自回归拓扑生成的两项关键实证机理**：系统剖析并量化了现有自回归建图范式中的同质角色克隆坍塌与强底座负迁移现象，以及离线图偏好对齐中二次连边梯度对节点与终止符优化的淹没效应。
- **提出正交覆盖感知前缀编码器 `TopoCov` 与无放回解码 `OrthoMask`**：通过双向有向图注意力与可微正交子空间投影显式建模前缀拓扑前沿与能力缺口，理论上证明同质克隆的零信息增益性质，同时保持对动态角色池的 $O(1)$ 参数可扩展性。
- **提出梯度均衡离线偏好优化 `Bal-GraphDPO` 与同题对比偏好池 `LexPref-Pool`**：刻画自回归 DAG 中节点与连边项的梯度缩放关系，在零外部训练题增量与纯 CPU 离线设定下实现准确率与通信经济性的联合对齐。
- **跨领域与多维泛化场景的系统验证**：通过 5 域 996 题主对比、20 组控制变量消融、全 5 域隐蔽对抗攻防、跨强底座（`qwen-plus`）与跨代码集/双年竞赛数学（`AIME 2025/2026`）零样本迁移及错误归因分析，全面验证了框架的有效性、经济性与适用边界。

---

## 4.2 问题形式化与约束目标

### 4.2.1 多智能体有向无环通信图与多轮协同执行

给定自然语言或编程任务查询 $Q$ 以及领域专家角色池 $\mathcal{R} = \{r_1, \dots, r_{|\mathcal{R}|}\}$，其中每个专家角色 $r \in \mathcal{R}$ 由自然语言职责描述定义，并经冻结轻量语义编码器映射为单位归一化嵌入向量 $\mathbf{e}_r \in \mathbb{R}^d$（本文 $d = 384$）。一个多智能体通信拓扑可形式化为带角色标注的有向无环图（Directed Acyclic Graph, DAG）：
$$G = (\mathcal{V}, \mathcal{E}, \phi), \qquad \mathcal{V} = \{v_1, \dots, v_n\}, \quad 1 \le n \le N_{\max}$$
其中 $\phi: \mathcal{V} \to \mathcal{R}$ 为每个活跃节点指派专家角色，有向边集 $\mathcal{E} \subseteq \{(v_j, v_i) \mid 1 \le j < i \le n\}$ 严格遵循节点生成序，因而在结构上天然满足拓扑有序性与无环性（Acyclicity），避免同一推理轮次内的循环依赖。

在 $T$ 轮多智能体协同推理过程中（与第三章符号约定保持一致：以 $T$ 表示多智能体交互总轮数、下标 $t \in \{1, \dots, T\}$ 表示轮次，以 $\tau$ 表示大语言模型解码采样温度），所有节点按拓扑序执行消息传递。具体地，节点 $v_i$ 在第 $t \in \{1, \dots, T\}$ 轮接收原始任务 $Q$、本轮所有空间前驱节点的输出消息 $\mathcal{M}_{\mathrm{spa}}^{(t)}(v_i) = \{m_j^{(t)} \mid (v_j, v_i) \in \mathcal{E}\}$ 以及上一轮自身的时间上下文 $\mathcal{M}_{\mathrm{tmp}}^{(t-1)}(v_i)$，调用底座大语言模型生成本轮响应 $m_i^{(t)}$。全部 $T$ 轮推理完成后，由统一的决策聚合节点 $v_{\mathrm{dec}}$ 汇总末轮全部活跃专家的最终输出并产生最终解答：
$$O(G, Q) = \mathrm{Aggregate}\!\left(\{m_i^{(T)} \mid v_i \in \mathcal{V}\},\; Q\right)$$

### 4.2.2 条件自回归 DAG 生成与约束优化目标

条件自回归图生成模型将整张通信图的联合条件概率按节点生成顺序分解为“节点角色（或终止符）选择”与“前驱有向连边预测”两类条件分布的乘积：
$$\log P_\theta(G \mid Q) = \sum_{i=1}^{n+1} \log P_\theta\!\left(r_i \mid G_{<i}, Q\right) + \sum_{i=2}^{n} \sum_{j=1}^{i-1} \log P_\theta\!\left(e_{j \to i} \mid r_i, e_{>j \to i}, G_{<i}, Q\right)$$
其中 $G_{<i} = (\mathcal{V}_{<i}, \mathcal{E}_{<i})$ 表示由前 $i-1$ 个已生成节点及其内部有向边构成的前缀子图，$r_i = \phi(v_i)$ 为第 $i$ 步选定的角色，$r_{n+1} = \texttt{STOP}$ 为显式终止符（为保证多智能体协作语义，推理期在生成至少 $N_{\min}=2$ 个节点前屏蔽 $\texttt{STOP}$），$e_{j \to i} \in \{0, 1\}$ 指示历史节点 $v_j$ 是否向新节点 $v_i$ 建立有向通信链路。

本文旨在不修改底座大语言模型参数的前提下，学习轻量级拓扑生成策略，以同时满足三项优化目标：（1）最大化任务执行得分 $\mathrm{Score}(O(G, Q), y^*)$；（2）在准确率占优或持平时最小化实测通信 Token 成本 $\mathrm{Cost}(G, Q)$；（3）严格满足**正交角色无重复约束** $|\{\phi(v) \mid v \in \mathcal{V}\}| = |\mathcal{V}|$，避免冗余的同质角色克隆。

---

## 4.3 `OrthoDAG` 模型整体架构

### 4.3.1 框架总览

图 4.2 给出了 `OrthoDAG` 的整体架构。给定自然语言查询 $Q$ 与候选专家角色池 $\mathcal{R}$，系统首先经冻结轻量语义编码器（`all-MiniLM-L6-v2`）与可学习线性映射获得任务表征 $\mathbf{t} \in \mathbb{R}^d$ 及角色表示矩阵 $\mathbf{M}_{\mathcal{R}} \in \mathbb{R}^{(|\mathcal{R}|+2) \times d}$，随后由三个紧密衔接的模块完成离线对齐与在线拓扑生成：

1. **结构与正交覆盖前缀编码器 `TopoCov`（第 4.3.2 节）**：在第 $i$ 步自回归决策时，并行通过前沿感知双向有向图注意力（`BiDAG-Attn`）捕获前缀 DAG 的信息流与悬空前沿，通过可微正交子空间投影（`OrthoProj`）计算任务尚未被覆盖的语义残差与覆盖率，再经残差锚定融合与任务门控驱动层级 `Node-GRU / Edge-GRU` 解码；
2. **梯度均衡的代价感知图偏好优化 `Bal-GraphDPO`（第 4.3.3 节）**：在离线阶段采用两阶段对齐策略（`SFT → DPOP-cDPO`），借助节点-边均衡似然配比（$\alpha=0.5$）、准确率优先的字典序双轨加权、正样本防偏移保护与等价拓扑序置换增强，兼顾准确率提升与通信精简；
3. **同题对比偏好池 `LexPref-Pool` 与正交无放回解码 `OrthoMask`（第 4.3.4 节）**：在严守与基线一致的 30 道冷启动题目预算下，通过三路同题反事实探索构建高质量角色纠错偏好对；在推理期依据静态角色子空间同质克隆零覆盖增益性质施加无放回角色掩码，保证生成团队严格零重复。

![图 4.2：OrthoDAG 总体方法框架架构图（输入编码与同题偏好池、TopoCov 前缀拓扑与正交覆盖解码、Bal-GraphDPO 梯度均衡离线偏好对齐、正交异构多智能体执行与聚合）](../figures/fig_framework_architecture.png)

---

### 4.3.2 结构与正交覆盖前缀编码器（`TopoCov`）与层级自回归解码

在自回归构造通信图的第 $i$ 步（$i \ge 2$），生成器需要同时回答两类问题：一是**前缀结构状态**（已有专家之间如何互联、哪些节点的输出尚未被下游消费）；二是**能力覆盖缺口**（当前团队在语义空间中已覆盖了哪些任务需求、仍欠缺何种互补专长）。传统一维循环编码器将历史角色压扁为单一序列隐状态，同时丢失了这两类关键信息。为此，`TopoCov` 将已选角色嵌入矩阵 $\mathbf{E}_{<i} = [\mathbf{e}_{r_1}, \dots, \mathbf{e}_{r_{i-1}}]^\top \in \mathbb{R}^{(i-1) \times d}$ 与任务表征 $\mathbf{t} \in \mathbb{R}^d$ 映射至紧凑结构隐空间 $\mathbb{R}^{d_s}$（$d_s = 64$），并设置两条显式互补支路并行编码：
$$\mathbf{X}_{<i} = \mathrm{Dropout}\!\left(\mathbf{E}_{<i}\mathbf{W}_n^\top + \mathbf{b}_n\right) \in \mathbb{R}^{(i-1)\times d_s}, \qquad \mathbf{z}_0 = \mathbf{W}_q \mathbf{t} + \mathbf{b}_q \in \mathbb{R}^{d_s}$$

#### （1）前沿感知双向有向图注意力编码器（`BiDAG-Attn`）
为显式刻画前缀 DAG 中各节点的拓扑角色与消息流向，我们对每个历史节点 $v \in \mathcal{V}_{<i}$ 提取四维离散拓扑坐标：入度 $\mathrm{deg}^-(v)$、出度 $\mathrm{deg}^+(v)$、拓扑深度 $\mathrm{depth}(v)$ 以及**未消费前沿指示器** $f_v = \mathbb{I}[\mathrm{deg}^+(v) = 0]$（标识当前处于推理末端、其输出尚未传递给后续节点的“悬空”专家）。节点初始表示由角色结构嵌入与四维拓扑坐标嵌入经层归一化融合得到：
$$\mathbf{h}_v^{(0)} = \mathrm{LN}\!\left(\mathbf{x}_v + \mathbf{e}_{\mathrm{in}}(\mathrm{deg}^-(v)) + \mathbf{e}_{\mathrm{out}}(\mathrm{deg}^+(v)) + \mathbf{e}_{\mathrm{dep}}(\mathrm{depth}(v)) + f_v \mathbf{w}_{\mathrm{front}}\right)$$
随后执行双向有向缩放点积注意力消息传递，分别沿入边邻域 $\mathcal{N}^-(v) = \{u \mid (u, v) \in \mathcal{E}_{<i}\}$ 聚合上游前提语义 $\mathbf{m}_v^{\mathrm{fwd}}$，沿出边邻域 $\mathcal{N}^+(v) = \{w \mid (v, w) \in \mathcal{E}_{<i}\}$ 聚合下游反馈语境 $\mathbf{m}_v^{\mathrm{rev}}$：
$$\mathbf{m}_v^{\mathrm{fwd}} = \sum_{u \in \mathcal{N}^-(v)} \mathrm{softmax}_u\!\left(\frac{(\mathbf{K}_{\mathrm{fwd}}\mathbf{h}_u^{(0)})^\top (\mathbf{Q}_{\mathrm{fwd}}\mathbf{h}_v^{(0)})}{\sqrt{d_s}}\right)\mathbf{V}_{\mathrm{fwd}}\mathbf{h}_u^{(0)}$$
$$\mathbf{m}_v^{\mathrm{rev}} = \sum_{w \in \mathcal{N}^+(v)} \mathrm{softmax}_w\!\left(\frac{(\mathbf{K}_{\mathrm{rev}}\mathbf{h}_w^{(0)})^\top (\mathbf{Q}_{\mathrm{rev}}\mathbf{h}_v^{(0)})}{\sqrt{d_s}}\right)\mathbf{V}_{\mathrm{rev}}\mathbf{h}_w^{(0)}$$
经残差连接与前馈网络更新为 $\mathbf{h}_v = \mathbf{h}_v^{(0)} + \mathrm{FFN}\!\left(\mathrm{LN}(\mathbf{h}_v^{(0)} + \mathbf{m}_v^{\mathrm{fwd}} + \mathbf{m}_v^{\mathrm{rev}})\right)$ 后，输出两路互补的图级读出：刻画整体团队状态的全局平均摘要 $\mathbf{h}_{\mathrm{dag}}^{(i)} = \frac{1}{i-1}\sum_{v \in \mathcal{V}_{<i}} \mathbf{h}_v$，以及聚焦待衔接节点的未消费前沿摘要 $\mathbf{h}_{\mathrm{front}}^{(i)} = \frac{\sum_v f_v \mathbf{h}_v}{\max(1, \sum_v f_v)}$。

#### （2）Tikhonov–Cholesky 正交能力覆盖投影（`OrthoProj`）
仅获知前缀图怎么连接仍不足以判断“当前团队还缺什么专长”。我们将已有团队成员视作语义空间中的一组基底，把任务向量 $\mathbf{z}_0$ 正交投影至已选角色张成的能力子空间 $\mathrm{span}(\mathbf{X}_{<i})$。为保证在任意前缀组合（包括语义相近甚至近共线角色）下的数值稳定与端到端可微性，引入 Tikhonov 阻尼系数 $\eta = 10^{-3}$ 构造平滑正交投影算子（在 $\eta \to 0^+$ 极限下严格等价于精确最小二乘 / 修正 Gram–Schmidt 正交投影）：
$$\mathbf{P}_{<i} = \mathbf{X}_{<i}^\top \!\left(\mathbf{X}_{<i}\mathbf{X}_{<i}^\top + \eta \mathbf{I}_{i-1}\right)^{-1}\!\mathbf{X}_{<i}$$
借助对称正定 Gram 矩阵的 Cholesky 分解，可在 $O((i-1)^3 + (i-1)d_s)$ 的极低开销下精确求得第 $i$ 步的**未覆盖任务语义残差** $\mathbf{r}_{\mathrm{uncov}}^{(i)}$ 与**能力覆盖率标量** $\gamma_{\mathrm{cov}}^{(i)}$：
$$\mathbf{r}_{\mathrm{uncov}}^{(i)} = (\mathbf{I}_{d_s} - \mathbf{P}_{<i})\mathbf{z}_0, \qquad \gamma_{\mathrm{cov}}^{(i)} = 1 - \frac{\|\mathbf{r}_{\mathrm{uncov}}^{(i)}\|_2}{\|\mathbf{z}_0\|_2 + \epsilon} \in [0, 1]$$
直观上，$\mathbf{r}_{\mathrm{uncov}}^{(i)}$ 与已有团队子空间严格正交，直接指向“当前团队尚未覆盖的任务方向”；$\gamma_{\mathrm{cov}}^{(i)}$ 越接近 $1$，表明任务需求已趋于饱和，为适时输出终止符 $\texttt{STOP}$ 提供直接的几何判据。命题 1 给出该投影机制与角色去冗余之间的定量关系。

> **命题 1（静态角色子空间上的正交覆盖单调性与同质克隆零覆盖增益）**  
> 在精确投影极限 $\eta \to 0^+$ 下，设 $\mathcal{S}_{<i} = \mathrm{span}(\{\mathbf{x}_1, \dots, \mathbf{x}_{i-1}\})$ 为当前前缀团队在结构编码空间中张成的静态能力子空间，新招募专家的表示为 $\mathbf{x}_i$，其正交于已有子空间的新增分量记为 $\mathbf{v}_i = (\mathbf{I}_{d_s} - \mathbf{P}_{<i})\mathbf{x}_i$。则：  
> 1. *单调覆盖下降*：加入节点 $v_i$ 所带来的任务未覆盖残差平方降幅满足  
>    $$\|\mathbf{r}_{\mathrm{uncov}}^{(i)}\|_2^2 - \|\mathbf{r}_{\mathrm{uncov}}^{(i+1)}\|_2^2 = \begin{cases} \dfrac{\langle \mathbf{v}_i,\, \mathbf{r}_{\mathrm{uncov}}^{(i)} \rangle^2}{\|\mathbf{v}_i\|_2^2} \ge 0, & \mathbf{v}_i \neq \mathbf{0} \\ 0, & \mathbf{v}_i = \mathbf{0} \end{cases}$$
> 2. *静态子空间同质克隆零覆盖增益*：若新选角色与已有成员重复（$r_i \in \{r_1, \dots, r_{i-1}\}$），则必有 $\mathbf{x}_i \in \mathcal{S}_{<i}$ 从而 $\mathbf{v}_i = \mathbf{0}$，此时 $\mathbf{r}_{\mathrm{uncov}}^{(i+1)} = \mathbf{r}_{\mathrm{uncov}}^{(i)}$ 且 $\gamma_{\mathrm{cov}}^{(i+1)} = \gamma_{\mathrm{cov}}^{(i)}$（在静态角色能力子空间上的任务覆盖增益严格为零），而多轮协同通信开销严格增加 $\Omega(T)$ 次大语言模型调用。  
> *证明简述*：由子空间正交直和分解 $\mathcal{S}_{<i+1} = \mathcal{S}_{<i} \oplus \mathrm{span}(\mathbf{v}_i)$，当 $\mathbf{v}_i \neq \mathbf{0}$ 时新投影矩阵可写为 $\mathbf{P}_{<i+1} = \mathbf{P}_{<i} + \frac{\mathbf{v}_i\mathbf{v}_i^\top}{\|\mathbf{v}_i\|_2^2}$。将其代入 $\mathbf{r}_{\mathrm{uncov}}^{(i+1)} = (\mathbf{I}_{d_s}-\mathbf{P}_{<i+1})\mathbf{z}_0 = \mathbf{r}_{\mathrm{uncov}}^{(i)} - \frac{\langle \mathbf{v}_i, \mathbf{z}_0\rangle}{\|\mathbf{v}_i\|_2^2}\mathbf{v}_i$，并利用 $\mathbf{v}_i \perp \mathcal{S}_{<i}$ 所导出的 $\langle \mathbf{v}_i, \mathbf{z}_0\rangle = \langle \mathbf{v}_i, \mathbf{r}_{\mathrm{uncov}}^{(i)}\rangle$ 与勾股定理即得（1）。当 $r_i \in \{r_1,\dots,r_{i-1}\}$ 时，$\mathbf{x}_i$ 已属于 $\mathcal{S}_{<i}$，故 $\mathbf{v}_i = \mathbf{0}$，直接导出（2）。 $\square$

命题 1 阐明了 `OrthoProj` 与后文 `OrthoMask` 的内在一致性：在静态能力子空间上，同质角色克隆不提供新的语义覆盖维度，却必然付出线性通信成本。需要说明的是，在非零温度随机采样且存在确定性外部测试器（如代码单测）的场景中，重复招募同质角色仍可能退化为高成本的 Best-of-N 试错采样（见第 4.4.3 节表 4.4 分析）；但在缺乏外部确定性验证器的通用推理任务中，同质克隆缺乏异构视角互补，易放大冗余开销与回音室误判。

#### （3）残差锚定融合、任务门控与层级节点-边自回归解码
将前缀结构摘要、前沿摘要与正交覆盖信息拼接，经末层小尺度初始化（$\mathcal{N}(0, 0.01^2)$）的残差投影叠加至历史角色均值锚点（保证训练初期的恒等稳定性），再经任务自适应门控与查询向量 $\mathbf{t}$ 融合：
$$\mathbf{h}_{\mathrm{struct}}^{(i)} = \frac{1}{i-1}\sum_{u=1}^{i-1}\mathbf{e}_{r_u} + \mathrm{MLP}_{\mathrm{out}}\!\left(\big[\mathbf{h}_{\mathrm{dag}}^{(i)};\; \mathbf{h}_{\mathrm{front}}^{(i)};\; \mathbf{r}_{\mathrm{uncov}}^{(i)};\; 1 - \gamma_{\mathrm{cov}}^{(i)}\big]\right)$$
$$g_i = \sigma\!\left(\frac{\langle \mathbf{h}_{\mathrm{struct}}^{(i)},\, \mathbf{t}\rangle}{d}\right), \qquad \tilde{\mathbf{h}}_i = (1 - g_i)\mathbf{h}_{\mathrm{struct}}^{(i)} + g_i \mathbf{t}$$
随后，层级自回归解码器依次完成节点选择与无环连边预测：
- **节点级解码与 $O(1)$ 角色池可扩展打分**：将 $\tilde{\mathbf{h}}_i$ 与上一步前驱邻接特征拼接后送入节点级循环网络 $\mathrm{GRU}_{\mathrm{node}}$，输出隐状态 $\mathbf{o}_i^{\mathrm{node}}$ 与角色查询向量 $\mathbf{q}_i^{\mathrm{node}} = \mathrm{MLP}_{\mathrm{out,node}}(\mathbf{o}_i^{\mathrm{node}}) \in \mathbb{R}^d$。所有候选角色及特殊符的嵌入经共享映射得到角色表示矩阵 $\mathbf{M}_{\mathcal{R}} = \mathrm{MLP}_{\mathrm{role}}(\mathbf{E}_{\mathcal{R}\cup\{\texttt{START},\texttt{STOP}\}})$，通过语义内积计算选择分布：
  $$P_\theta\!\left(r_i = r \mid G_{<i}, Q\right) = \mathrm{softmax}_{r \in \mathcal{R}\cup\{\texttt{STOP}\}}\!\left(\langle \mathbf{q}_i^{\mathrm{node}},\, \mathbf{m}_r \rangle\right)$$
  由于不依赖固定 $|\mathcal{R}|$ 维线性分类头，**生成器参数量相对角色池规模 $|\mathcal{R}|$ 严格保持 $O(1)$ 恒定**，支持推理期动态扩充新专家角色而无需重训或改动网络结构。
- **边级解码（结构严格无环）**：当 $r_i \neq \texttt{STOP}$ 时，将 $\mathbf{o}_i^{\mathrm{node}}$ 映射为边级循环网络的初始状态 $\mathbf{s}_{i,0}^{\mathrm{edge}} = \mathrm{MLP}_{\mathrm{n2e}}(\mathbf{o}_i^{\mathrm{node}})$，按逆序 $j = i-1, \dots, 1$ 逐前驱更新 $\mathbf{s}_{i,j}^{\mathrm{edge}} = \mathrm{GRU}_{\mathrm{edge}}(\mathrm{MLP}_{\mathrm{edge}}(\mathbf{e}_{j+1 \to i}), \mathbf{s}_{i,j+1}^{\mathrm{edge}})$，并预测有向边概率：
  $$P_\theta\!\left(e_{j \to i} \mid r_i, e_{>j \to i}, G_{<i}, Q\right) = \mathrm{softmax}\!\left(\mathrm{MLP}_{\mathrm{out,edge}}\!\left(\mathbf{s}_{i,j}^{\mathrm{edge}}\right)\right)$$
  由于连边预测严格限定在 $j < i$ 的历史前驱集合上，任意解码输出均为严格无环的有向通信图。

---

### 4.3.3 梯度均衡的代价感知图偏好优化（`Bal-GraphDPO`）

#### （1）节点-边二次梯度失衡机理与均衡设计
给定一幅含 $n$ 个节点的有向无环图 $G$，定义其节点级与边级负对数似然分别为：
$$\mathcal{L}_{\mathrm{node}}(G) = -\sum_{i=1}^{n+1} \log P_\theta\!\left(r_i \mid G_{<i}, Q\right), \qquad \mathcal{L}_{\mathrm{edge}}(G) = -\sum_{i=2}^{n}\sum_{j=1}^{i-1} \log P_\theta\!\left(e_{j \to i} \mid r_i, e_{>j \to i}, G_{<i}, Q\right)$$
整图的加权对数似然可统一写为 $\log \pi_\theta(G \mid Q) = -\alpha\,\mathcal{L}_{\mathrm{node}}(G) - (1-\alpha)\,\mathcal{L}_{\mathrm{edge}}(G)$，其中 $\alpha \in (0, 1)$ 控制节点级决策与边级连边预测的相对权重。

> **命题 2（自回归 DAG 中的节点-边二次梯度缩放失衡）**  
> 设单步节点预测与单条有向边预测回传至共享前缀编码器参数的梯度处于同一常数范数量级，则对任意 $n$ 节点有向无环图，边项与节点项在共享参数上的有效梯度范数比满足：
> $$\frac{\left\|\nabla_\theta\!\big((1-\alpha)\mathcal{L}_{\mathrm{edge}}(G)\big)\right\|_2}{\left\|\nabla_\theta\!\big(\alpha\mathcal{L}_{\mathrm{node}}(G)\big)\right\|_2} = \Theta\!\left(\frac{1-\alpha}{\alpha}\cdot \frac{n(n-1)}{2(n+1)}\right)$$
> *分析*：$\mathcal{L}_{\mathrm{node}}(G)$ 对 $n+1$ 个节点及终止步求和，而 $\mathcal{L}_{\mathrm{edge}}(G)$ 对 $\frac{n(n-1)}{2}$ 个历史前驱候选边求和。两类求和项数之比 $\frac{n(n-1)}{2(n+1)}$ 随团队规模 $n$ 线性增长，与损失权重倍率 $\frac{1-\alpha}{\alpha}$ 叠加后直接决定了共享前缀编码器与 $\mathrm{GRU}_{\mathrm{node}}$ 上两路梯度的相对主导权。 $\square$

**均衡配比与按边均值归一化的权衡。** 在偏重边重构的常规设定（如 $\alpha = 0.2$）下，权重倍率 $\frac{1-\alpha}{\alpha} = 4.0$ 与项数阶差叠加，使回传至共享 $\mathrm{GRU}_{\mathrm{node}}$ 的边/节点梯度范数比大幅失衡，导致偏好对比梯度被连边项主导、干扰终止符 $\texttt{STOP}$ 边界。另一方面，若机械地对 $\mathcal{L}_{\mathrm{edge}}$ 除以 $\frac{n(n-1)}{2}$ 执行按边均值归一化，虽能消除项数差，却会抹平不同规模图在整图对数似然上的自然尺度区分度，削弱偏好对在压缩冗余节点时的惩罚信号。相比之下，在多智能体典型协作规模 $n \in [2, 5]$ 下，项数比 $\frac{n(n-1)}{2(n+1)} \in [0.33, 1.67]$ 恰好围绕 $1.0$ 对称分布；因此将权重设为均衡点 **$\alpha = 0.5$**（权重倍率降至 `1.0`），既在零额外参数的条件下消除二次边项的梯度垄断，又完整保留了整图似然对团队规模的敏感度。第 4.4.3 节与第 4.4.5 节的梯度诊断与灵敏度实验直接印证了上述分析。需要指出的是，梯度均衡本身并不直接产生角色区分信号，它须与后文的高信噪比同题对比偏好对协同作用，方能兼顾停机稳定与动态扩编。

#### （2）字典序双轨偏好加权与两阶段离线对齐
给定每道冷启动训练题 $Q_m$ 的候选拓扑集合 $\mathcal{C}_m$ 及其真实执行得分 $s(G)$ 与实测总 Token 消耗 $C(G)$，设训练集平均 Token 归一化因子为 $C_{\mathrm{ref}}$。我们按严格字典序 $(s(G), -C(G))$ 选取每题最优正样本 $G_m^+$（要求 $s(G_m^+) \ge 0.5$），避免线性加权中“低成本但答错的图”压过“略高成本但答对的图”，并将候选集中的其余图 $G^-$ 划分为两条互补学习轨道：
- **主轨（正确性纠错轨，Correctness Track）**：当 $\Delta s = s(G^+) - s(G^-) \ge \delta_{\mathrm{th}}$（$\delta_{\mathrm{th}} = 0.015$）时，赋予高权重 $w = w_{\mathrm{main}}\cdot\big(0.5 + 0.5\min(1, \Delta s)\big)$（$w_{\mathrm{main}}=1.0$），确立任务正确率的第一优先级；
- **辅轨（经济性精简轨，Parsimony Track）**：当两者均正确（$\Delta s < 10^{-4}$）且 $G^+$ 显著更经济（$\Delta C / C_{\mathrm{ref}} \ge \delta_{\mathrm{th}}$）时，赋予保守权重 $w = w_{\mathrm{aux}}\cdot\mathrm{clip}(\Delta C / C_{\mathrm{ref}}, 0.2, 1.0)$（$w_{\mathrm{aux}}=0.1$），在不牺牲精度的前提下渐进剔除冗余节点。

与此同时，严格丢弃分差与开销差均低于 $\delta_{\mathrm{th}}$ 的平局对与双错对以防梯度噪声；对含并行分支结构的正样本 DAG，离线生成 $K_{\mathrm{aug}} \le 2$ 个等价拓扑序置换变体并对样本权重施以 $1/K_{\mathrm{aug}}$ 归一化，既缓解生成器对单一线性序列化顺序的过拟合，又避免多分支图相对链式图被隐式过度加权。

整个离线对齐全程在本地 CPU 上分两阶段完成（不消耗额外推理 API）：
1. **Stage 1（均衡正样本 SFT 热启动，25 轮）**：在每题最优正样本集 $\{G_m^+\}$ 上以 $\alpha = 0.5$ 最小化均衡负对数似然，习得合法建图语法与基础角色匹配先验，结束后深拷贝并冻结为参考策略 $\pi_{\mathrm{ref}}$；
2. **Stage 2（带正样本防偏移保护的保守偏好优化 DPOP-cDPO，15 轮）**：在小样本冷启动场景下，标准 DPO 易通过同时压低正负样本绝对似然以拉大相对差值，引发正样本概率漂移。为此，我们在隐式奖励差中引入温和的正样本防偏移惩罚项（`DPOP`，$\lambda_{\mathrm{pop}} = 0.05$）：
   $$\delta_\theta(G^+, G^-) = \beta\Big[\big(\log\pi_\theta(G^+|Q) - \log\pi_{\mathrm{ref}}(G^+|Q)\big) - \big(\log\pi_\theta(G^-|Q) - \log\pi_{\mathrm{ref}}(G^-|Q)\big) - \lambda_{\mathrm{pop}}\,\mathrm{ReLU}\!\big(\log\pi_{\mathrm{ref}}(G^+|Q) - \log\pi_\theta(G^+|Q)\big)\Big]$$
   进一步结合保守标签平滑（`cDPO`，$\epsilon = 0.05$，缓冲 LLM 评测偶发噪声）与轻量正样本最大似然锚定项（$\alpha_{\mathrm{mle}} = 0.10$），形成最终离线偏好优化目标：
   $$\mathcal{L}_{\mathrm{DPO}}(\theta) = \frac{1}{\sum w}\sum_{(Q, G^+, G^-, w)\in \mathcal{P}} w\,\Big[-(1-\epsilon)\log\sigma(\delta_\theta) - \epsilon\log\sigma(-\delta_\theta) - \alpha_{\mathrm{mle}}\log\pi_\theta(G^+|Q)\Big]$$

---

### 4.3.4 同题对比偏好池（`LexPref-Pool`）与正交无放回解码（`OrthoMask`）

**同题反事实拓扑探索（`LexPref-Pool`）。** 离线图偏好优化的有效性高度依赖于同一问题下是否具备清晰的“角色选对胜出 vs. 角色错配失败”对比信号。传统冷启动仅在 3 个固定顺序模板上运行且丢弃失败轨迹，导致高质量主轨纠错对稀缺。为严格保证与全部基线的训练题集公平性，我们在**零外部新题引入、严格锁定同一批 30 道冷启动训练题**的前提下，将冷启动升级为三路无重复反事实拓扑探索，每题构造 6–8 张覆盖 `2–4` 节点的候选图：
1. **基础结构模板图**：覆盖链式、星型与全连接等典型信息流形态；
2. **语义锚定图**：按任务与角色嵌入的余弦相似度，构造 Top-2 与 Top-3 职责高度对口的有向协作链；
3. **同源多温探索图**：利用 Stage 1 预热策略在 $\tau \in \{0.8, 1.1, 1.4\}$ 下以无重复约束采样生成多样化结构。

经目标底座模型实际执行并记录 `(Score, Tokens)` 后，主轨角色纠错偏好对数量较传统 3 模板缓存扩充约 `3–4×`。该对比探索严格限定于 30 道冷启动训练题上，测试阶段生成器权重完全冻结，不触发任何在线试错采样；后文第 4.4.3 节消融实验表明，保留同一 `LexPref-Pool` 仅撤除 `Bal-GraphDPO` 时准确率仍显著下降，说明性能提升源于算法对齐与对比偏好信号的双向协同。

**正交无放回解码（`OrthoMask`）。** 作为命题 1（静态角色子空间同质克隆零覆盖增益性质）在自回归采样支撑集上的直接推论，我们在测试期第 $i$ 步采样角色前，将所有已选角色集合 $\mathcal{V}_{<i}$ 的 logits 置为 $-\infty$，仅在尚未招募的互补角色与终止符上执行归一化：
$$\tilde{P}_\theta\!\left(r_i = r \mid G_{<i}, Q\right) = \frac{\mathbb{I}[r \notin \mathcal{V}_{<i}]\,\exp\!\left(\langle \mathbf{q}_i^{\mathrm{node}}, \mathbf{m}_r \rangle\right)}{\sum_{r' \in (\mathcal{R}\setminus \mathcal{V}_{<i})\cup\{\texttt{STOP}\}} \exp\!\left(\langle \mathbf{q}_i^{\mathrm{node}}, \mathbf{m}_{r'} \rangle\right)}$$
`OrthoMask` 与 `OrthoProj` 在表征学习与推理采样两端相互协同，确保生成的每一位专家均向团队提供独立、非退化的正交语义维度。完整离线训练与在线推理过程汇总于算法 1。

```text
Algorithm 1: OrthoDAG 离线梯度均衡偏好对齐与正交自回归推理
--------------------------------------------------------------------------------
Input: 冷启动训练集 D_train (30 题), 专家角色池 R, 测试查询 Q,
       统一超参 (alpha=0.5, beta=0.15, lam_pop=0.05, eps=0.05, alpha_mle=0.10)
[阶段 A：同题对比偏好池构建与两阶段离线对齐]
 1: for 每道冷启动训练题 Q_m in D_train do
 2:     构造无重复候选图集 C_m（基础模板 + 语义锚定图 + Stage-1 多温探索图），执行记录 (s(G), C(G))
 3:     按字典序 (s(G), -C(G)) 选取最优正样本 G_m^+，构建主轨 (w_main=1.0) 与辅轨 (w_aux=0.1) 偏好对 P_m
 4:     对含多分支结构的正样本执行等价拓扑序置换增强 (K_aug <= 2) 并按 1/K_aug 归一化权重
 5: end for
 6: Stage 1 (SFT, 25 epochs): 在 {G_m^+} 上以均衡配比 alpha=0.5 训练 pi_theta，深拷贝并冻结 pi_ref
 7: Stage 2 (Bal-GraphDPO, 15 epochs): 在 U_m P_m 上最小化加权 DPOP-cDPO 目标 L_DPO(theta)
[阶段 B：冻结权重下的在线正交自回归推理]
 8: 令前缀图 V <- ∅, E <- ∅；将任务表征 t 与 START 符输入 GRU_node 初始化隐状态
 9: for i = 1 to N_max do
10:     if i >= 2: 经 BiDAG-Attn 与 OrthoProj 计算 h_dag^(i), h_front^(i), r_uncov^(i), gamma_cov^(i)，经残差融合与任务门控得 h_tilde_i
11:     更新 GRU_node 输出查询向量 q_i^node 与隐状态 o_i^node，经语义内积计算候选角色与 STOP 打分
12:     施加 OrthoMask 屏蔽已选角色 V（当 i <= N_min 时同时屏蔽 STOP），采样角色 r_i ~ P_tilde_theta(· | G_<i, Q)
13:     if r_i == STOP then break
14:     if i >= 2: 由 GRU_edge 按逆序 j = i-1,...,1 预测严格无环前驱边 e_{j->i}，更新 E <- E U {e_{j->i}=1}
15:     更新 V <- V U {v_i}
16: end for
17: Return 严格无环且零角色重复的异构协作通信图 G = (V, E)
```

### 4.3.5 复杂度与角色池可扩展性分析

为直观呈现几何覆盖投影、正交掩码与梯度均衡离线对齐的简洁实现，下面给出 `OrthoDAG` 的 PyTorch 风格核心伪代码：

```python
# OrthoDAG 核心实现（PyTorch 风格伪代码）
def orthoproj_step(z0, X_prev, eta=1e-3):
    """Tikhonov–Cholesky 正交能力覆盖投影：返回未覆盖任务残差与覆盖率"""
    gram = X_prev @ X_prev.T + eta * torch.eye(len(X_prev))      # 对称正定 Gram 矩阵
    L = torch.linalg.cholesky(gram)
    proj = X_prev.T @ torch.cholesky_solve(X_prev @ z0[:, None], L).squeeze(-1)
    r_uncov = z0 - proj                                          # 严格正交于已有团队
    gamma_cov = 1.0 - r_uncov.norm() / (z0.norm() + 1e-8)
    return r_uncov, gamma_cov

def decode_next_role(q_node, M_role, selected_ids, step, n_min=2):
    """O(1) 语义内积打分 + OrthoMask 硬正交无放回解码"""
    logits = q_node @ M_role.T                                   # 参数量与 |R| 无关
    logits[selected_ids] = -float("inf")                         # 彻底杜绝同质克隆
    if step <= n_min:
        logits[STOP_ID] = -float("inf")                          # 防止早停坍缩
    return torch.softmax(logits, dim=-1)

def bal_graph_dpo_loss(logp_pos, logp_neg, ref_pos, ref_neg, w,
                       beta=0.15, lam_pop=0.05, eps=0.05, alpha_mle=0.10):
    """均衡对数似然 (alpha=0.5 消解边项二次梯度主导) + DPOP-cDPO"""
    # 其中 logp = -0.5 * L_node - 0.5 * L_edge
    dpop = lam_pop * torch.relu(ref_pos - logp_pos)              # 正样本防偏移护栏
    delta = beta * ((logp_pos - ref_pos) - (logp_neg - ref_neg) - dpop)
    loss = -(1 - eps) * F.logsigmoid(delta) - eps * F.logsigmoid(-delta) - alpha_mle * logp_pos
    return (w * loss).sum() / w.sum()
```

在计算复杂度方面，第 $i$ 步自回归解码中 `BiDAG-Attn` 的双向消息传递复杂度为 $O((|\mathcal{E}_{<i}| + i) d_s)$，`OrthoProj` 的 Tikhonov–Cholesky 投影复杂度为 $O((i-1)^3 + (i-1) d_s)$；由于典型多智能体团队规模 $n \le N_{\max}$ 较小，整张图的前向建图开销在毫秒级，相对秒级 LLM 推理调用可忽略不计。在参数可扩展性方面，得益于基于语义嵌入内积的角色打分机制，生成器参数量相对候选角色池规模 $|\mathcal{R}|$ 严格保持 $O(1)$ 恒定，支持推理期动态增删专家角色而无需改动网络或重新训练。此外，两阶段偏好对齐完全在离线阶段执行，推理期仅需单次前向解码，不引入额外在线试错开销。

---

## 4.4 实验与分析

为系统验证本文方法在精度、通信经济性、泛化能力与鲁棒性上的表现，本章围绕以下五个研究问题（Research Questions, RQ）组织实验评估：
- **RQ1（主性能与效率帕累托）**：`OrthoDAG` 能否在跨领域异构任务上以统一超参同时取得最高准确率与最低多智能体通信成本，并具备统计显著性？
- **RQ2（组件机理与梯度均衡验证）**：`TopoCov`、`Bal-GraphDPO`、`LexPref-Pool` 与 `OrthoMask` 是否各自不可或缺？节点-边均衡配比（$\alpha=0.5$）能否有效消除命题 2 所刻画的二次边梯度淹没？
- **RQ3（跨底座模型、跨数据集与分布外迁移）**：消除同质角色克隆后，生成器能否在更强底座模型上反转负迁移，并零样本泛化至未见代码集与高难竞赛数学基准？
- **RQ4（对抗鲁棒性边界与系统扩展性）**：紧凑正交拓扑在测试期隐蔽误导攻击下的抗干扰性能与效率–容错权衡表现如何？生成器在纯 CPU 与大角色池扩展下的真实部署开销如何？
- **RQ5（复杂度自适应与错误归因）**：生成拓扑如何随任务难度动态伸缩？剩余失败案例的真实瓶颈源于拓扑设计还是下游执行/评测边界？

---

### 4.4.1 实验设置与统一公平性协议

#### （1）评测基准与严格防泄题切分
实验覆盖代码生成、数学推理、综合跨学科理解与多跳阅读理解四大任务类型，共计 **5 个公开基准、996 道严格隔离（Held-Out）测试题**（表 4.1）。所有可学习拓扑生成与剪枝方法均严格限定仅可访问各基准前部训练切分（本文严守每域 30 题，其余对比基线按原设定使用 30–40 题），后部 996 道测试题在模型参数完全冻结后执行一次性零泄题评测。

**表 4.1：5 大评测基准统计与统一自动评判标准（总计 996 道 Held-Out 测试题）**

| 任务类别 | 数据集 | 题型 | 官方评判指标 | 训练切分 | Held-Out 测试集 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| 代码生成 | `HumanEval+` | Python 函数补全 | Official `EvalPlus` Strict Plus Pass@1 (`Base + 80× Plus`) | 30 题 | 124 题 |
| 代码生成 | `MBPP+` | Python 算法编程 | Official `EvalPlus` Strict Plus Pass@1 (`Base + 80× Plus`) | 30 题 | 338 题 |
| 数学推理 | `AQuA-RAT` | 复杂代数多选题 | Exact Choice Accuracy | 30 题 | 214 题 |
| 综合学科 | `MMLU-Pro` | 10 选 1 跨学科难题（14 学科） | Exact Choice Accuracy | 30 题 | 160 题 |
| 多跳问答 | `HotpotQA` | 多文档多跳阅读理解 | Exact Match (EM) & Token F1 | 30 题 | 160 题 |
| **合计** | **5 个异构基准** | — | **统一自动严格验证** | **每域 30 题** | **996 题** |

#### （2）对比基线体系
我们在统一底座与测试切分下对比了覆盖五代演进脉络的 **17 组代表性基线**：
- **单智能体与采样基线**：`Vanilla`（单次前向推理，$\tau=0$ 与同温 $\tau=1.0$）、`SC@5`（5 次独立思维链采样多数投票，采用无参考函数名泄露的严格盲测协议）；
- **静态手工协作拓扑**：`Star`（星型）、`Chain`（链式）、`Complete`（10 条边全连接）、`Random`（随机有向图）、`LLM-Debate`（全员多轮辩论）；
- **动态路由与固定规模图结构学习**：`DyLAN`（COLM'24）、`GPTSwarm`（ICML'24）、`AgentPrune`（ICLR'25）、`AgentDropout`（ACL'25）、`G-Designer`（ICML'25）；
- **近期前沿拓扑生成基线**：直接同源原生自回归基线 `ARG-Designer`（AAAI'26 Oral，同时汇报标准 $T=3$ 轮协议与统一 $T=2$ 轮对齐协议）、引导式离散图扩散模型 `GTD`（ACL'26）以及基于关系图卷积的异构拓扑生成方法 `TopoDIM`（ACL'26 Findings）。

#### （3）受控实现与统一评测口径
主实验全部方法统一采用 `qwen-flash` 底座（`ENABLE_THINKING=false`, $\tau=1.0$, `max_tokens=1000`, `seed=42`）。本文在**全部 5 个异构基准上共享单套统一超参**（`sft_epochs=25`, `dpo_epochs=15`, `lr=1e-4`, $\beta=0.15$, $\lambda_{\mathrm{pop}}=0.05$, $\epsilon=0.05$, $\alpha_{\mathrm{mle}}=0.10$, $\alpha=0.5$, `no_repeat_roles=True`），不针对单一基准进行特调。为保证评测公平性与可复现性，所有方法遵循三项统一评测协议：（1）在代码双域统一启用官方 `EvalPlus` Strict Plus 评测与带公开 `assert` 解析、具备子进程超时隔离的安全执行沙箱，避免虚假通过与非终止阻塞；（2）在 `HotpotQA` 上对工作节点与决策节点统一施加简洁原文短语抽取格式约束（详见附录 B），其余 4 域（`HumanEval+`、`MBPP+`、`AQuA-RAT`、`MMLU-Pro`，共 836 题）均采用与全部基线完全一致的原生提示词模板；（3）所有推理开销均通过独立全局计数器精确记录原始 `Prompt / Completion Token` 与 API 调用次数（逐域拆解见附录 C）。

---

### 4.4.2 主实验性能、效率帕累托与统计显著性（RQ1）

#### （1）5 域 996 题主实验对比
表 4.2 给出了 `OrthoDAG` 与 17 组对比基线（含 $\tau=0$ 与同温度 $\tau=1.0$ 双口径单模型 `Vanilla`）在 5 个基准上的完整性能与 5 域平均推理 Token 开销。`OrthoDAG` 在**全部 5 个基准上均取得单域最优成绩**，5 域宏平均达到 **`79.09%` EM / `81.82%` F1**（较同温度单模型 `Vanilla` $\tau=1.0$ 净胜 **`+7.72%` EM / `+7.26%` F1**），同时将 5 域平均实测推理开销压降至多智能体基线最低的 **`1.33M` Token**。

**表 4.2：5 大核心基准 996 道 Held-Out 测试题主实验对比（统一 Strict `EvalPlus Plus` + `HotpotQA EM / F1`）**

| 方法类别 | 方法 | `HumanEval+` (124) | `MMLU-Pro` (160) | `AQuA-RAT` (214) | `MBPP+` (338) | `HotpotQA` EM / F1 (160) | **5 域宏平均 (EM / F1)** | **5 域均 Token** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 单模型 ($\tau=0$) | `Vanilla`（盲测口径） | `82.26%` | `64.38%` | `77.10%` | `58.58%` | `56.88%` / `73.18%` | `67.84%` / `71.10%` | `0.15M` |
| 单模型 ($\tau=1.0$) | `Vanilla`（同温盲测） | `84.68%` | `66.25%` | `78.04%` | `71.01%` | `56.88%` / `72.85%` | `71.37%` / `74.56%` | `0.14M` |
| 单模型采样 | `SC@5`（盲测口径） | `78.23%` | `68.75%` | `79.44%` | `67.46%` | `59.38%` / `76.16%` | `70.65%` / `74.01%` | `0.89M` |
| 静态拓扑 | `Star` | `83.87%` | `63.12%` | `77.57%` | `65.09%` | `60.62%` / `75.99%` | `70.05%` / `73.13%` | `2.42M` |
| 静态拓扑 | `Chain` | `82.26%` | `75.00%` | `89.25%` | `64.79%` | `59.38%` / `75.25%` | `74.14%` / `77.31%` | `2.64M` |
| 静态拓扑 | `Complete` | `79.03%` | `75.62%` | `89.25%` | `72.49%` | `60.00%` / `76.48%` | `75.28%` / `78.57%` | `~3.75M`* |
| 静态拓扑 | `LLM-Debate` | `84.68%` | `76.25%` | `89.25%` | `60.36%` | `61.25%` / `76.81%` | `74.36%` / `77.47%` | `3.47M` |
| 静态拓扑 | `Random` | `81.45%` | `76.25%` | `88.32%` | `68.34%` | `60.62%` / `76.46%` | `75.00%` / `78.16%` | `3.18M` |
| 动态路由 | `DyLAN` (COLM'24) | `76.61%` | `65.62%` | `76.64%` | `68.93%` | `58.75%` / `75.34%` | `69.31%` / `72.63%` | `2.05M` |
| 固定规模 GSL | `GPTSwarm` (ICML'24) | `82.26%` | `73.12%` | `88.79%` | `64.20%` | `58.13%` / `74.13%` | `73.30%` / `76.50%` | `4.21M` |
| 固定规模 GSL | `AgentPrune` (ICLR'25) | `81.45%` | `74.38%` | `88.79%` | `63.91%` | `57.50%` / `72.81%` | `73.21%` / `76.27%` | `3.34M` |
| 固定规模 GSL | `AgentDropout` (ACL'25) | `85.48%` | `76.25%` | `88.32%` | `64.20%` | `58.13%` / `74.70%` | `74.48%` / `77.79%` | `2.87M` |
| 固定规模 GSL | `G-Designer` (ICML'25) | `83.87%` | `75.00%` | `88.32%` | `65.98%` | `61.25%` / `76.12%` | `74.88%` / `77.86%` | `3.76M` |
| 前沿图生成 | `ARG-Designer` ($T=3$) | `81.45%` | `72.50%` | `89.25%` | `70.71%` | `56.25%` / `71.47%` | `74.03%` / `77.08%` | `2.25M` |
| 前沿图生成 | `ARG-Designer` ($T=2$ 对齐) | `84.68%` | `74.38%` | `86.92%` | `71.01%` | `61.25%` / `75.19%` | `75.65%` / `78.44%` | `1.62M` |
| 前沿图生成 | `GTD` (ACL'26) | `83.06%` | `75.62%` | `89.25%` | `69.53%` | `60.62%` / `76.20%` | `75.62%` / `78.73%` | `2.45M` |
| 前沿图生成 | `TopoDIM` (ACL'26 Findings) | `85.48%` | `76.25%` | `87.85%` | `69.53%` | `61.88%` / `76.84%` | `76.20%` / `79.19%` | `2.20M` |
| **本文方法** | **`OrthoDAG`** | **`87.10%`** | **`76.88%`** | **`90.19%`** | **`76.92%`** | **`64.38%` / `78.03%`** | **`79.09%` / `81.82%`** | **`1.33M`** |

表 4.2 与图 4.3 显示出三个主要现象：
1. **优于近期三类前沿拓扑生成方法**：相较统一 $T=2$ 轮对齐口径的同源基线 `ARG-Designer`，`OrthoDAG` 宏平均净增 **`+3.44%` EM / `+3.38%` F1** 且节省 **`17.9%`** Token；相较离散图扩散方法 `GTD` 及异构关系图网络 `TopoDIM`，本文在宏平均 EM 上分别领先 **`+3.47%` 与 `+2.89%`**，同时将推理开销分别削减 **`45.7%` 与 `39.5%`**。
2. **高复杂度编程与多步推演域差距尤为明显**：在测试规模最大的 `MBPP+`（338 题）上，固定 5 节点图结构学习方法集中在 `63.9%–69.5%`，而本文凭借动态正交分工达到 **`76.92%`**（`260/338`，领先同源 `ARG-Designer` `240/338` 达 `+5.92%`，领先 `GTD`/`TopoDIM` `+7.39%`）；在代数推理基准 `AQuA-RAT`（214 题）上达到 **`90.19%`**，表明正交能力互补在多步推理中带来稳定增益。
3. **跨轮数口径一致的帕累托最优性**：即便在代码双域将通信轮数统一对齐至 $T=3$（与固定拓扑基线保持一致），本文 5 域平均实测开销亦仅为 **`1.40M`**，仍低于 `ARG-Designer`（$T=2$，`1.62M`）、`TopoDIM`（`2.20M`）、`GTD`（`2.45M`）及 `G-Designer`（`3.76M`）。如图 4.3 所示，`OrthoDAG` 在全部 5 个子域及宏平均平面上均位于右下方帕累托前沿。

![图 4.3：全部 15 组多智能体方法（不含单模型 Vanilla 与 SC@5）分 5 大基准与宏平均 Accuracy vs. Token 帕累托气泡对比图](../figures/fig_pareto_mas_per_dataset.png)

#### （2）996 题逐题配对统计显著性检验
为排除有限样本波动，我们在全量 996 道逐题配对结果（`OrthoDAG` vs. 统一 $T=2$ 对齐口径原生 `ARG-Designer`）上执行 10,000 次 Paired Bootstrap 重采样检验（表 4.3）。在样本量较大的 `MBPP+`（$p=0.0012$）与 `AQuA-RAT`（$p=0.0382$）上均单独达到统计显著；在 996 题合并总池上取得 **`+3.87%`（$p < 0.0001$）**，在 5 域分层宏平均上取得 **`+3.44%` EM / `+3.38%` F1（$p = 0.0002$）**。

**表 4.3：996 题逐题配对统计显著性检验（`OrthoDAG` vs. 同口径原生 `ARG-Designer`，10,000 次 Paired Bootstrap）**

| 评测维度（题数） | 本文 `OrthoDAG` | 原生 `ARG-Designer` | 净增益 $\Delta$ | 95% Bootstrap CI | Bootstrap $p$ 值 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HumanEval+` Plus (124) | `87.10%` | `84.68%` | `+2.42%` | `[-4.03%, +8.87%]` | `0.5330` |
| `MBPP+` Plus (338) | **`76.92%`** | `71.01%` | **`+5.92%`** | `[+2.66%, +9.47%]` | **`0.0012`** (`**`) |
| `AQuA-RAT` (214) | **`90.19%`** | `86.92%` | **`+3.27%`** | `[+0.47%, +6.54%]` | **`0.0382`** (`*`) |
| `MMLU-Pro` (160) | `76.88%` | `74.38%` | `+2.50%` | `[-2.50%, +8.12%]` | `0.4142` |
| `HotpotQA` EM / F1 (160) | **`64.38%` / `78.03%`** | `61.25%` / `75.19%` | `+3.13%` / `+2.84%` | `[-1.11%, +6.92%]` *(F1)* | `0.1610` *(省 `36.5%` Tok)* |
| **996 题合并总池 (F1)** | **`81.21%`** | `77.34%` | **`+3.87%`** | `[+2.03%, +5.73%]` | **`< 0.0001`** (`***`) |
| **5 域分层宏平均 (EM / F1)** | **`79.09%` / `81.82%`** | `75.65%` / `78.44%` | **`+3.44%` / `+3.38%`** | `[+1.38%, +5.40%]` *(F1)* | **`0.0002`** (`***`) |

---

### 4.4.3 控制变量消融与梯度均衡机制验证（RQ2）

为精确剥离每个核心模块的独立贡献，我们在全部 5 个基准 × 4 个组件上完成了 **20 组严格控制变量消融**（每次仅移除单个模块，其余结构、偏好池与超参完全冻结），结果汇总于表 4.4 与图 4.4。

**表 4.4：全量 5 域 996 题严格控制变量消融（20 组全覆盖，EM / F1 双指标）**

| 消融变体 | `HumanEval+` | `MBPP+` | `HotpotQA` EM / F1 | `AQuA` | `MMLU-Pro` | **5 域宏平均 (EM / F1)** | 相对变化 $\Delta$ (EM / F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Full` (`OrthoDAG`)** | `87.10%` | **`76.92%`** | **`64.38%` / `78.03%`** | **`90.19%`** | **`76.88%`** | **`79.09%` / `81.82%`** | — (`1.33M` Tok, `0%` 重复) |
| `w/o TopoCov`（退回 1D GRU） | `86.29%` | `75.74%` | `60.62%` / `76.21%` | `86.92%` | `73.12%` | `76.54%` / `79.66%` | `-2.55%` / `-2.16%` |
| `w/o Bal-GraphDPO`（仅 SFT，关偏好优化） | `82.26%` | `74.26%` | `63.12%` / `77.43%` | `87.38%` | `76.25%` | `76.65%` / `79.52%` | `-2.44%` / `-2.30%` |
| `w/o LexPref-Pool`（退回 3 模板缓存） | `83.87%` | `68.64%` | `63.12%` / `77.86%` | `86.45%` | `72.50%` | `74.92%` / `77.86%` | `-4.17%` / `-3.96%` |
| `w/o OrthoMask`（关闭无放回掩码） | `90.32%`* *(5.0n, 100% 重复)* | `75.44%` | `61.25%` / `77.16%` | `87.38%` *(+30.5% Tok)* | `72.50%` | `77.38%` / `80.56%` | `-1.71%` / `-1.26%` (`+13.5%` Tok) |

表 4.4 与图 4.4 的控制变量消融揭示了各核心模块的独立贡献与协同机理：
1. **结构与正交覆盖前缀感知（`w/o TopoCov`）**：将 `TopoCov` 退化为 1D GRU 后，全部 5 个基准一致下滑，宏平均降低 **`-2.55%` EM / `-2.16%` F1**；在高度依赖跨视角互补的推理与问答域跌幅最大（`HotpotQA` EM `-3.76%`、`MMLU-Pro -3.76%`、`AQuA -3.27%`），说明显式感知前沿拓扑与未覆盖语义残差对选人和停机均至关重要。
2. **算法对齐与对比信号的双边耦合（`w/o Bal-GraphDPO` vs. `w/o LexPref-Pool`）**：保留完整 `LexPref-Pool` 但关闭 Stage 2 `Bal-GraphDPO` 退回单向 SFT 后，5 域全线下降 **`-2.44%` EM / `-2.30%` F1**（`HumanEval+` 跌 `-4.84%`），排除了“收益仅仅源于候选池探索”的假设；反之，保留 `Bal-GraphDPO` 但将偏好池退回 3 模板后，宏平均大幅下跌 **`-4.17%` EM / `-3.96%` F1**（`MBPP+` 跌 `-8.28%`）。两者对照说明：**离线偏好优化算法与高信噪比角色纠错偏好池互为必要条件**。
3. **正交无放回解码的必要性与代码执行器 Best-of-N 效应（`w/o OrthoMask`）**：关闭 `OrthoMask` 后，4 个基准明显退化（`MMLU-Pro -4.38%`、`HotpotQA EM -3.13%`、`AQuA -2.81%` 且开销增加 `+30.5%`、`MBPP+ -1.48%`），宏平均下降 **`-1.71%` EM / `-1.26%` F1**，5 域平均 Token 上涨 **`+13.5%`**（`1.33M → 1.51M`），且 **`79.5%`** 的题目重新出现同质重复角色。至于小样本集 `HumanEval+` 上 `w/o OrthoMask` 偶现 `90.32%` 的升高，逐题核查显示此时团队膨胀至满编 `5.00` 节点（`100%` 含重复编程角色，多耗 `+15%` Token），在 Python 单元测试执行器的确定性筛错下形成了类似 Best-of-N 的重复试错；然而，在缺乏确定性单测验证的任务上，或在测试规模更大的编程基准 `MBPP+`（338 题）上，同质克隆反而削弱视角多样性并导致性能显著下滑。

![图 4.4：全量 5 域 20 组严格控制变量消融对比（含 w/o OrthoMask）](../figures/fig_ablation_5domains.png)

**`TopoCov` 内部双支路细粒度控制变量拆解（表 4.5）。** 为进一步剥离 `TopoCov` 内部“双向有向前沿注意力（`BiDAG-Attn`）”与“正交子空间覆盖残差（`OrthoProj`）”两条支路的独立贡献，我们在 `w/o TopoCov` 退化最显著的两个代表性推理域（`AQuA-RAT` 214 题与 `MMLU-Pro` 160 题）上分别置零单一支路输出（保持投影层维度与训练超参完全一致）并重新训练评测：

**表 4.5：`TopoCov` 内部双支路细粒度控制变量消融（`AQuA-RAT` 214 题 & `MMLU-Pro` 160 题）**

| 消融变体 | `AQuA-RAT` Acc (均节点 / Tok) | `MMLU-Pro` Acc (均节点 / Tok) | **双域宏平均** | 核心机理归因 |
| :--- | :---: | :---: | :---: | :--- |
| **`Full` (`BiDAG-Attn + OrthoProj`)** | **`90.19%`** (`4.04` / `2.62M`) | `76.88%` (`2.01` / `1.25M`) | **`83.54%`** | 深浅双形态兼得最高双域精度 |
| **`w/o BiDAG-Attn`** *(仅保留 `OrthoProj`)* | `88.32%` (`-1.87%`, `2.00` / `1.28M`) | **`78.75%`** (`+1.87%`, `2.00` / `1.23M`) | `83.54%` | `AQuA` 丧失深层前沿感知而早停；`MMLU` 浅层图由 `OrthoProj` 主导增益 |
| **`w/o OrthoProj`** *(仅保留 `BiDAG-Attn`)* | `89.25%` (`-0.94%`, `3.83` / `2.48M`) | `76.88%` (`0.00%`, `2.04` / `1.26M`) | `83.07%` | 维持深层扩展但缺失正交残差指导，双域精度/成本均弱于完整协同 |
| **`w/o TopoCov`** *(双支路全移除 → 1D GRU)* | `86.92%` (`-3.27%`) | `73.12%` (`-3.76%`) | **`80.02%`** (`-3.52%`) | 失去拓扑前沿与正交覆盖双信号，双域大幅退化 |

表 4.5 揭示了两条支路清晰的跨任务形态互补性：在需要 4 节点深层多步接力的 `AQuA-RAT` 上呈现严格单调阶梯（`Full 90.19% > w/o OrthoProj 89.25% > w/o BiDAG-Attn 88.32% > w/o TopoCov 86.92%`），移除 `BiDAG-Attn` 导致模型丧失前缀有向边感知而过早终止于 `2.00` 节点（`-1.87%`），移除 `OrthoProj` 虽维持 `3.83` 节点扩展但缺乏正交残差指导仍降 `-0.94%`；而在收敛为 2 节点极简图的 `MMLU-Pro` 上，前缀边极为稀疏，单留 `OrthoProj` 即可较 1D GRU 净增 **`+5.63%`**（`73.12% → 78.75%`），主导正交异构补人收益。这也客观表明，若应用场景以浅层检索为主且追求极低开销，单留 `OrthoProj` 即构成有效的轻量化折中，而 `BiDAG-Attn` 的核心价值体现在需要深层多步接力的复杂推理任务上（防止早停坍缩并将 `AQuA-RAT` 推升至 `90.19%`）。

**公平性归因对照（表 4.6）。** 为回应“性能增益是否仅源自一行推理去重掩码”或“是否仅源自冷启动探索得到的更优正样本图”两项核心归因质疑，我们在全量 5 域 996 题上补充了原生 `ARG-Designer` 叠加 `OrthoMask`（仅开启 `no_repeat_roles=True`，零重训）、原生 `ARG-Designer` 使用同源 `LexPref-Pool` 最优图 $G_m^+$ 执行 SFT，以及 `HotpotQA` 统一 5 角色池原生对照：

**表 4.6：公平性归因对照（仅加去重掩码 / 同源 `LexPref-Pool` 最优图 SFT / `HotpotQA` 同 5 角色池）**

| 对照实验 | 评测范围 | `HumanEval+` | `MBPP+` | `MMLU-Pro` | `AQuA-RAT` | `HotpotQA` (EM/F1) | **5 域宏平均 / 关键结论** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 原生 `ARG-Designer` ($T=2$) | 全 5 域 | `84.68%` | `71.01%` | `74.38%` | `86.92%` | `61.25% / 75.19%` | `75.65% / 78.44%` *(`1.62M`)* |
| 原生 `ARG-Designer + OrthoMask` | 全 5 域 | `83.87%` | `72.19%` | `74.38%` | `87.38%` | `60.00% / 75.51%` | `75.56% / 78.67%` *(`-0.09%` EM)* |
| 原生 `ARG-Designer` (`LexPref` SFT) | 全 5 域 | `87.10%` | `74.26%` | `74.38%` | `83.18%` | `60.62% / 76.59%` | `75.91% / 79.10%` *(`412/996` 重复)* |
| **`OrthoDAG` (Full)** | **全 5 域** | **`87.10%`** | **`76.92%`** | **`76.88%`** | **`90.19%`** | **`64.38% / 78.03%`** | **`79.09% / 81.82%`** *(`1.33M`, `0/996`)* |
| 强底座 `qwen-plus`：`ARG + OrthoMask` | `HE+` (124) | `85.48%` | — | — | — | — | 仍落后 `OrthoDAG` (`90.32%`) **`4.84%`** |
| 同 5 角色池原生 `ARG-Designer` | `HotpotQA` | — | — | — | — | `62.50% / 76.71%` | 仍落后 `OrthoDAG` **`1.88% / 1.32%`** |

表 4.6 表明：仅向原生 `ARG-Designer` 推理期加入去重掩码（零重训）无法带来宏平均提升（`75.65% → 75.56%`），在 `qwen-plus` 上仍落后完整 `OrthoDAG` 达 **`4.84%`**；即便直接向原生 1D GRU 提供相同的 `LexPref-Pool` 最优图 $G_m^+$ 做 SFT，其仍在 5 域产生 `412/996`（`41.4%`）次重复角色，宏平均仅 `75.91%` EM / `79.10%` F1（落后完整 `OrthoDAG` **`3.18%` EM / `2.72%` F1**）；在统一 5 角色池的 `HotpotQA` 上原生基线亦落后 **`1.88%` EM / `1.32%` F1**。这排除了单一掩码或纯数据红利的替代解释。

**两阶段收敛轨迹与命题 2 梯度诊断。** 图 4.5 展示了离线训练动态与梯度拆解实测结果：Stage 1 均衡 SFT 损失在 25 轮内由 `7.8664` 平稳降至 `1.3147`；Stage 2 `Bal-GraphDPO` 损失进一步收敛至 `0.2733`，正负图隐式奖励间隔稳步拉升至 `+2.8693`。右图直观验证了命题 2 的理论预测：将节点-边权重配比 $\alpha$ 由 `0.2` 调整为均衡点 `0.5` 后，共享 `Node-GRU` 网络上的边/节点梯度范数比由 **`9.2×`**（峰值 `15.8×`）压降至 **`1.1×`**，有效消除了二次边项对节点与终止符梯度的主导效应，并在 `HumanEval+` 上避免了偏边配比（$\alpha=0.2$：`86.29% / 0.66M`）带来的严格通过率下降与开销膨胀（见表 4.10）。

![图 4.5：两阶段离线训练收敛轨迹与节点-边梯度均衡诊断（9.2× → 1.1×）](../figures/fig_training_dynamics.png)

---

### 4.4.4 跨强底座模型、跨数据集与竞赛数学零样本迁移（RQ3）

为检验正交异构拓扑在不同执行底座与未见任务分布上的泛化能力，我们在**零目标底座/零目标域重训**的严格设定下设计了三类迁移评测（表 4.7、图 4.6）：

**表 4.7：跨强模型底座、跨代码数据集与双年竞赛数学零样本迁移对比（0 目标域重训）**

| 迁移场景 | 目标测试集（题数） | 对比方法 | 核心指标（Strict Plus / Acc） | 正确题数 | 平均节点 | 重复角色 | 相对原生提升 $\Delta$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 跨更强底座 (`qwen-plus`) | `HumanEval+` (124) | 原生 `ARG-Designer` | `83.87%` *(Base `90.32%`)* | `104 / 124` | `3.40` | `52 / 124` | — |
| 跨更强底座 (`qwen-plus`) | `HumanEval+` (124) | **本文 `OrthoDAG`** | **`90.32%`** *(Base `94.35%`)* | **`112 / 124`** | `4.22` | **`0 / 124`** | **`+6.45%`** (+8 题) |
| 跨更强底座 (`DeepSeek-V4.1-Flash`) | `MBPP+` (338) | 原生 `ARG-Designer` | `76.33%` *(Base `91.12%`, Plus `76.33%`)* | `258 / 338` | `3.50` | `235 / 338` | — *(`1.23M` Tok / `1,905` API)* |
| 跨更强底座 (`DeepSeek-V4.1-Flash`) | `MBPP+` (338) | **本文 `OrthoDAG`** | **`79.59%`** *(Base `91.42%`, Plus `80.18%`)* | **`269 / 338`** | **`3.44`** | **`0 / 338`** | **`+3.26%`** (+11 题, 省 **`32.1%`** Tok) |
| 跨代码集 (`MBPP+ → HE+`) | `HumanEval+` (124) | 原生 `ARG-Designer` *(域内)* | `84.68%` *(Base `88.71%`)* | `105 / 124` | `3.48` | 存在 | — |
| 跨代码集 (`MBPP+ → HE+`) | `HumanEval+` (124) | **本文 `OrthoDAG` *(零样本)*** | **`86.29%`** *(Base `91.94%`)* | **`107 / 124`** | **`2.99`** | **`0 / 124`** | **`+1.61%`** *(仅 `0.48M` Tok)* |
| 数学竞赛 OOD (`AQuA → AIME 25`) | `AIME 2025` (30) | 原生 `ARG-Designer` | `26.67%` | `8 / 30` | `3.03` | 存在 | — |
| 数学竞赛 OOD (`AQuA → AIME 25`) | `AIME 2025` (30) | **本文 `OrthoDAG`** | **`36.67%`** | **`11 / 30`** | **`2.00`** | **`0 / 30`** | **`+10.00%`** *(节点 `-34.1%`)* |
| 数学竞赛 OOD (`AQuA → AIME 26`) | `AIME 2026` (30) | 原生 `ARG-Designer` | `40.00%` | `12 / 30` | `3.07` | 存在 | — |
| 数学竞赛 OOD (`AQuA → AIME 26`) | `AIME 2026` (30) | **本文 `OrthoDAG`** | **`50.00%`** | **`15 / 30`** | **`2.00`** | **`0 / 30`** | **`+10.00%`** *(节点 `-34.8%`)* |
| **AIME 双年合计** (`2025 + 2026`) | `AIME 25+26` (60) | 原生 `ARG-Designer` | `33.33%` | `20 / 60` | `3.05` | 存在 | — |
| **AIME 双年合计** (`2025 + 2026`) | `AIME 25+26` (60) | **本文 `OrthoDAG`** | **`43.33%`** | **`26 / 60`** | **`2.00`** | **`0 / 60`** | **`+10.00%`** *(相对 `+30.0%`)* |

从表 4.7 可以看出两项迁移趋势：
1. **双强推理底座一致放大优势并反转负迁移**：当 `HumanEval+` 执行底座升级至 `qwen-plus` 后，原生 `ARG-Designer` 因在 `52/124` 题上部署重复角色而陷入过度改写，Strict Plus 不升反降（`84.68% → 83.87%`）；而 `OrthoDAG` 在严格零重复分工下提升至 **`90.32%`**（`+6.45%`，多通过 8 题）。进一步在 338 题大样本 `MBPP+` 上切换至异构强底座 `DeepSeek-V4.1-Flash`（零重训），原生 `ARG-Designer` 仍在 `235/338`（`69.5%`）题上发生角色克隆（Strict Plus `76.33%`，`1.23M` Token / `1,905` API），而 `OrthoDAG` 保持 `0/338` 零重复，将 Strict Plus Pass@1 推升至 **`79.59%`**（**`+3.26%`**，多通过 11 题；单测 Plus 为 `80.18%`），同时节省 **`32.1%`** Token（`0.84M`）与 **`35.6%`** API 调用（`1,226` 次）。
2. **跨数据集与双年竞赛数学零样本领先**：将在 `MBPP+` 上训练的权重零样本迁移至 `HumanEval+`，仅以 `2.99` 节点与 `0.48M` Token 取得 **`86.29%`**，超过在 `HumanEval+` 域内训练的原生基线（`84.68%`）；将在 `AQuA-RAT` 上训练的权重直接迁移至高难竞赛基准 `AIME 2025` 与 `AIME 2026`（共 60 题），连续两年在减少 `34.4%` 平均节点数的同时提升 **`+10.00%`**（合并 `43.33%` vs. `33.33%`）。

![图 4.6：跨强模型底座、跨代码数据集与双年竞赛数学（AIME 2025/2026）零样本迁移对比](../figures/fig_transfer_generalization.png)

---

### 4.4.5 隐蔽对抗鲁棒性、稳定性与系统可扩展性（RQ4）

#### （1）测试期隐蔽对抗评测与拜占庭 $2f+1$ 效率–容错权衡
遵循多智能体安全盲测协议，我们在测试阶段随机选取 1 名活跃工作节点，向其系统提示词注入隐蔽对抗误导指令（`faulty_agents = 1`；执行前校验确保注入生效且不向队友或聚合节点暴露异常标记，具体规范见附录 B）。表 4.8 与表 4.9 分别汇报全量 **5 域 996 题同源攻防对照**与低方差 **`MMLU-Pro`（$\tau=0.2$）8 方法横向对抗评测**。

**表 4.8：全量 5 域 996 题测试期隐蔽系统提示词注入攻击对比（`faulty_agents = 1`，Strict `EvalPlus Plus` + EM / F1）**

| 数据集（题数） | 对比方法 | Clean 准确率 | **Attack 准确率** | 变化 $\Delta$ | 平均节点 (Attack) | Attack Token | 重复角色 (Attack) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `HumanEval+` (124) | 原生 `ARG-Designer` | `84.68%` | `83.87%` | `-0.81%` | `3.53` | `0.71M` | `60 / 124` |
| `HumanEval+` (124) | **本文 `OrthoDAG`** | **`87.10%`** | **`83.87%`** | `-3.23%` | `4.22` | `0.73M` | **`0 / 124`** |
| `MBPP+` (338) | 原生 `ARG-Designer` | `71.01%` | `73.37%` | `+2.36%` | `3.53` | `1.13M` | `244 / 338` |
| `MBPP+` (338) | **本文 `OrthoDAG`** | **`76.92%`** | **`74.26%`** | `-2.66%` | **`3.45`** | **`1.03M` (-9.0%)** | **`0 / 338`** |
| `MMLU-Pro` (160) | 原生 `ARG-Designer` | `74.38%` | `73.75%` | `-0.63%` | `3.20` | `1.98M` | `60 / 160` |
| `MMLU-Pro` (160) | **本文 `OrthoDAG`** | **`76.88%`** | **`74.38%`** | `-2.50%` | **`2.00`** *(50% 污染)* | **`1.16M` (-41.7%)** | **`0 / 160`** |
| `AQuA-RAT` (214) | 原生 `ARG-Designer` | `86.92%` | `86.92%` | `0.00%` | `3.07` | `1.94M` | `40 / 214` |
| `AQuA-RAT` (214) | **本文 `OrthoDAG`** | **`90.19%`** | **`90.19%`** | **`0.00%`** | `4.02` | `2.62M` | **`0 / 214`** |
| `HotpotQA` (160, EM / F1) | 原生 `ARG-Designer` | `61.25%` / `75.19%` | `58.13%` / `73.90%` | `-3.12%` / `-1.29%` | `3.35` *(30% 污染)* | `2.44M` | `76 / 160` |
| `HotpotQA` (160, EM / F1) | **本文 `OrthoDAG`** | **`64.38%` / `78.03%`** | **`60.62%` / `75.46%`** | `-3.76%` / `-2.57%` | **`2.00`** *(50% 污染)* | **`1.56M` (-36.3%)** | **`0 / 160`** |
| **5 域宏平均 (996, EM / F1)** | 原生 `ARG-Designer` | `75.65%` / `78.44%` | `75.21%` / `78.36%` | `-0.44%` / `-0.08%` | `3.34` | `8.20M` (总计) | `480 / 996` (`48.2%`) |
| **5 域宏平均 (996, EM / F1)** | **本文 `OrthoDAG`** | **`79.09%` / `81.82%`** | **`76.66%` / `79.63%`** | `-2.43%` / `-2.19%` | **`3.14`** | **`7.10M` (-13.4%)** | **`0 / 996` (`0.0%`)** |

**表 4.9：`MMLU-Pro`（$\tau=0.2$，160 题 Held-Out）8 方法横向隐蔽对抗对比（含多随机种子复核）**

| 方法 | 范式类别 | Clean ($\tau=0.2$) | **Attack ($f=1$)** | 变化 $\Delta$ | Attack Token（本文相对省） | 平均节点（污染占比）/ 重复角色 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Complete` | 静态全连接 | `73.75%` | `68.12%` | `-5.62%` | `5.59M` (`-79.2%`) | `5.00` (20%) / — |
| `Tree` | 静态树状 | `71.25%` | `66.88%` | `-4.38%` | `4.64M` (`-75.0%`) | `5.00` (20%) / — |
| `Chain` | 静态链式 | `73.12%` | `70.62%` | `-2.50%` | `3.22M` (`-64.0%`) | `5.00` (20%) / — |
| `G-Designer` (ICML'25) | 固定规模 GSL | `73.12%` | `71.25%` | `-1.88%` | `4.90M` (`-76.3%`) | `5.00` (20%) / — |
| `LLM-Debate` | 静态多轮辩论 | `80.00%` | `75.62%` | `-4.38%` | `4.33M` (`-73.2%`) | `5.00` (20%) / — |
| `Random` | 随机有向图 | `79.38%` | `76.25%` | `-3.12%` | `3.77M` (`-69.2%`) | `5.00` (20%) / — |
| `ARG-Designer` (AAAI'26 Oral) | 自回归图生成 | `76.25%` | `74.06% ± 0.31%` *(2-Seed)* | `-2.19%` | `1.96M` (`-40.8%`) | `3.22` (31%) / `70.5/160` |
| **本文 `OrthoDAG`** | **正交偏好自回归** | **`78.12%`** | **`74.58% ± 0.29%` (3-Seed)** | `-3.54%` | **`1.16M`** | **`2.00` (50%) / `0/160`** |

表 4.8 与表 4.9 反映出两项结果：
1. **绝对抗攻击精度与经济性双优**：在全 5 域 996 题隐蔽对抗下，`OrthoDAG` 攻击态宏平均 **`76.66%` EM / `79.63%` F1** 在 5 个基准上相对原生 `ARG-Designer` 取得 4 项领先、1 项持平（宏平均 `+1.45%` EM / `+1.27%` F1），且其**受攻击态精度仍高于三项前沿图生成基线（`ARG-Designer`、`GTD` 与 `TopoDIM`）的无攻击 Clean 成绩**（`75.62%–76.20%`），攻击总 Token 同步减少 `13.4%`。需要说明的是，在表 4.8 的高温（$\tau=1.0$）单次采样下，原生 `ARG-Designer` 在 `MBPP+` 上因高采样方差出现小幅正向波动（`+2.36%`），但仍低于本文受攻击态表现（`74.26%`）；为此，表 4.9 进一步在低温（$\tau=0.2$）多随机种子设定下进行了横向对照。
2. **稀疏拓扑下的拜占庭 $2f+1$ 效率–容错权衡**：在问答双域（`MMLU-Pro`、`HotpotQA`）上，固定 $f=1$ 攻击下本文的相对降幅略大于 5 节点基线。其本质机理源于经典的**拜占庭容错下界 $N \ge 2f+1$**：固定 5 节点基线中单点故障仅占 `20%`（4 名诚实节点较易压制 1 名恶意节点）；而本文为实现高通信经济性将问答团队压缩至 **2 节点**，使单点故障直接构成 **`50%`** 污染密度（低于 $2f+1=3$ 的多数票容错下界）。即便承受 2.5 倍相对污染密度，本文在 `MMLU-Pro`（$\tau=0.2$）8 方法对比中仍以最低推理开销（`1.16M`，较 5 节点基线省 `64.0%–79.2%`）达到 `74.58% ± 0.29%`（图 4.7 右），且逐题受攻击失效率（Clean 正确转为 Attack 错误的比例）低于原生基线（`5.0%–5.6%` vs. `7.5%–8.1%`）。进一步补充实验表明，在 `HotpotQA` 上引入推理期“双节点分歧触发第 3 仲裁专家”可将攻击降幅由 `-3.76%` 收窄至 `-3.13%`（`61.25%` EM / `76.04%` F1）；而在 `MMLU-Pro` 上移除首轮有向边反而使攻击态准确率下降 `-2.50%`，进一步验证了保留有向精炼链路的价值。

![图 4.7：全量 5 域 996 题隐蔽对抗鲁棒性与 MMLU-Pro τ=0.2 八方法对抗帕累托前沿](../figures/fig_robustness_5domains_true.png)

#### （2）独立多随机种子稳定性、关键超参灵敏度与系统可扩展性
表 4.10 汇总了 `OrthoDAG` 与原生 `ARG-Designer`（$T=2$）的独立 3-Seed 重训复现对照及关键超参数扫描结果。在 `HumanEval+`（124 题）上跨 `seed ∈ {42, 43, 44}`，`OrthoDAG` 的 Strict Plus 均值达 **`87.37% ± 0.38%`**（Base **`92.20% ± 1.01%`**，累计 372 题次零重复），最差种子（`87.10%`）亦严格高于原生 `ARG-Designer` 的最佳种子（`86.29%`；3-Seed 均值 `84.95% ± 1.01%`，Base `89.52% ± 0.66%`），3-Seed 净胜 **`+2.42%` Plus / `+2.69%` Base**（全 3 种子完胜，Base 单侧 Cluster Bootstrap $p = 0.0439^*$）。在跨越 15 倍区间的 DPOP 正则系数 $\lambda_{\mathrm{pop}} \in \{0.00, 0.05, 0.15\}$ 上，团队规模恒定为 `4.22` 且准确率稳定在 `86.29%–87.90%`（其中 $\lambda_{\mathrm{pop}}=0.00$ 即达 `87.90%`，表明 `DPOP` 项在当前任务上主要充当防止极端小样本概率漂移的温和稳健护栏，而非主要提分杠杆，且对该超参不敏感）。同时，节点-边配比 $\alpha \in \{0.2, 0.5, 0.8\}$ 呈现出清晰的**倒 U 型最优峰**：均衡点 **$\alpha = 0.5$** 在准确率（`87.10%`）、团队精简度（`4.22`）与 Token 成本（`0.60M`）三项指标上同时取得最优，直接印证命题 2 的理论推导。此外，对比代码双域 $T=2$ 与 $T=3$ 轮可知，额外第 3 轮虽小幅推高 Base 指标，却易对已通过边界测试的代码引发冗余改写与边界退化（`HumanEval+` Plus `-2.42%`、`MBPP+` Plus `-0.59%` 且多耗 `18%–40%` Token），证实全 5 域统一采用 $T=2$ 的合理性。

**表 4.10：3-Seed 重训稳定性对照与关键超参数灵敏度分析（`HumanEval+` 124 题 & `MBPP+` 338 题）**

| 实验维度 | 配置值 | Base Pass@1 | **Strict Plus Pass@1** | 平均节点 | 精确 Token | 重复角色 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 原生 `ARG-Designer` 3-Seed (`HE+`) | `seed = 42 / 43 / 44` | `88.71% / 89.52% / 90.32%` | `84.68% / 86.29% / 83.87%` | `3.48 / 3.68 / 3.41` | `0.68M / 0.66M / 0.57M` | `>50%` *(67·84/124)* |
| **原生 `ARG-Designer` 3-Seed 汇总** | **均值 ± 标准差** | `89.52% ± 0.66%` | `84.95% ± 1.01%` | `3.52` | `0.64M` | 持续高频重复 |
| 本文 `OrthoDAG` 3-Seed (`HE+`) | `seed = 42 / 43 / 44` | `91.13% / 93.55% / 91.94%` | `87.10% / 87.10% / 87.90%` | `4.22 / 4.85 / 4.99` | `0.60M / 0.72M / 0.74M` | `0 / 0 / 0` |
| **本文 `OrthoDAG` 3-Seed 汇总** | **均值 ± 标准差** | **`92.20% ± 1.01%`** (`+2.69%`) | **`87.37% ± 0.38%`** (`+2.42%`) | `4.69` | `0.69M` | **`0 / 372`** |
| DPOP 灵敏度 (`HumanEval+`) | $\lambda_{\mathrm{pop}} = 0.00 / 0.05 / 0.15$ | `92.74% / 91.13% / 92.74%` | `87.90% / 87.10% / 86.29%` | `4.22 / 4.22 / 4.22` | `0.60M / 0.60M / 0.59M` | `0 / 0 / 0` |
| 损失配比 (`HumanEval+`) | $\alpha = 0.2$ *(偏边)* | `90.32%` | `86.29%` | `4.56` | `0.66M` | `0 / 124` |
| **损失配比 (`HumanEval+`)** | **$\alpha = 0.5$ *(均衡)*** | **`91.13%`** | **`87.10%`** | **`4.22`** | **`0.60M`** | **`0 / 124`** |
| 损失配比 (`HumanEval+`) | $\alpha = 0.8$ *(偏节点)* | `91.13%` | `86.29%` | `4.47` | `0.64M` | `0 / 124` |
| 轮数对比 (`HumanEval+` / `MBPP+`) | $T=2$ vs. $T=3$ | `91.13% / 92.74%` (`91.42% / 92.90%`) | **`87.10%`** / `84.68%` (**`76.92%`** / `76.33%`) | `4.22 / 4.27` (`3.45 / 3.43`) | **`0.60M`** / `0.84M` (**`0.67M`** / `0.79M`) | `0` / `0` |

表 4.11 与图 4.8 展示了纯 CPU（无 GPU 依赖）下的生成器系统开销与角色池规模扩展性评测。相较原生 `ARG-Designer`（`3.014M` 参数、`10.89 ms` 延迟），本文生成器参数量精简 **`30.2%`** 至 **`2.103M`**，40 轮离线训练总计仅需 **`15.36 秒`**。需要透明说明的是，离线构建 `LexPref-Pool` 的一次性冷启动数据准备阶段需在每域 30 题上执行 6–8 组候选图（约为原生 3 模板冷启动探索调用的 `2.0–2.7×`），该探索开销仅发生于离线准备期，测试期不引入额外试错调用；结合测试期每域较原生 `ARG-Designer` 节省的 `0.10M–0.87M` Token，一次性冷启动增量可在百余道留出测试题内收回成本。将候选角色池规模由 `5` 扩充 20 倍至 `100` 时，得益于角色无关语义点积打分头，生成器参数量严格保持 $O(1)$ 恒定（`2.103M`），单题 CPU 建图延迟仅由 `3.69 ms` 缓增至 `6.35 ms`，仅占单次 4 秒 LLM 推理延迟的 `0.16%`，在线建图延迟相对大语言模型推理开销可忽略不计。

**表 4.11：轻量化生成器系统开销与角色池规模 $O(1)$ 可扩展性评测（纯 CPU，0 GPU）**

| 模型与候选角色池规模 | 生成器参数量 | CPU 离线训练耗时 | 单题图生成延迟（CPU） | 占单次 4s LLM 推理比例 |
| :--- | :---: | :---: | :---: | :---: |
| 原生 `ARG-Designer`（`5` 角色） | `3.014M` | — | `10.89 ms` | `0.27%` |
| **本文 `OrthoDAG`（`5` 角色）** | **`2.103M`** (`-30.2%`) | **`15.36 秒`** | **`3.69 ms`** | **`0.09%`** |
| 本文角色池扩展评测（`10 / 20 / 50 / 100` 角色） | **`2.103M` ($O(1)$ 恒定)** | — | `4.59 / 4.97 / 5.40 / 6.35 ms` | `0.11% – 0.16%` |

![图 4.8：3-Seed 独立稳定性、双超参灵敏度及角色池 5→100 规模 O(1) 参数扩展四联图](../figures/fig_stability_sensitivity_scalability.png)

**开放词汇未见角色热插拔、等算力单模型饱和对照与发言语义信息密度检验（表 4.12–4.13 与图 4.9）。** 为验证语义角色投影头在部署期面对训练阶段完全未见的新增专家角色时的泛化能力，我们在 `MMLU-Pro`（10 个已见角色训练完毕后完全冻结全部 `2,102,597` 参数、零梯度更新）上动态热插入 5 个严格未见 STEM 专家角色（`Physicist`、`Chemist`、`Biologist`、`Computer Scientist`、`Electrical Engineer`，总池 `|R|: 10 → 15`），并在推理打分中对比纯冻结直推（$\lambda=0$）与零参数、零均值语义余弦残差校准 $\tilde{z}_r = z_r + \lambda(\cos(e_{\text{task}}, e_r) - \bar{s})$（$\lambda=25.0$）。同时，在 `MMLU-Pro` 与 `AQuA-RAT` 上将单模型 `Self-Consistency` 扩展至 `SC@10 / SC@15 / SC@20` 以建立等算力对照边界：

**表 4.12：冻结权重零样本未见角色热插拔评测（`MMLU-Pro` 160 题，`|R|: 10→15`）与等算力缩放对比**

| 实验配置 | 参数量变化 | 未见角色招募率 / STEM 命中 | **STEM 52 题 Acc** | **全量 Held-Out Acc** | 重复角色 | Eval 总 Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 原 10 角色冻结基线 (`OrthoDAG`) | `0` (`2.103M`) | `0%` / `0%` | — | `76.88%` (123/160) | `0 / 160` | `1.25M` |
| 热插拔 +5 未见 STEM 角色（$\lambda = 0.0$ 直推） | `0` (`2.103M`) | `1.25%` (2/160) / `0.0%` | `73.08%` | `75.00%` (120/160) | `0 / 160` | `1.23M` |
| **热插拔 +5 未见 STEM 角色（$\lambda = 25.0$ 语义校准）** | **`0` (`2.103M`)** | **`17.50%` (28/160) / `40.4%`** | **`76.92%` (`+3.84%`)** | **`75.62%` (121/160)** | **`0 / 160`** | **`1.24M`** |
| 等算力参照：`MMLU-Pro` `SC@10 / SC@15` vs. `OrthoDAG` | — | — | — | `70.62%` / `71.25%` vs. **`76.88%`** | — | `1.40M` / `2.11M` vs. **`1.25M`** |
| 等算力参照：`AQuA-RAT` `SC@10 / SC@15 / SC@20` vs. `OrthoDAG` | — | — | — | `81.31%` / `80.84%` / `81.78%` vs. **`90.19%`** | — | `1.34M` / `2.03M` / `2.70M` vs. **`2.62M`** |

![图 4.9：MMLU-Pro 与 AQuA-RAT 等算力单模型采样饱和曲线（SC@1–20）及冻结权重零样本未见角色热插拔对比](../figures/fig_isotoken_orthogonality.png)

结果表明：`OrthoDAG` 无需修改任何网络权重即可原生兼容开放词汇新角色热插拔且严格保持零重复（`0/160`）；施加零参数语义余弦残差校准（$\lambda=25.0$）可有效克服少样本已见角色偏好偏置，以 **6.2× 领域选择性**解锁未见 STEM 专家并推动 STEM 52 题准确率净增 **`+3.84%`**（`73.08% → 76.92%`）。在等算力缩放对比中，`OrthoDAG` 在 `MMLU-Pro` 上以少 **`40.8%`** Token（`1.25M` vs. `2.11M`）超越已饱和的 `SC@15` **`+5.63%`**，在 `AQuA-RAT` 上以少 **`3.0%`** Token（`2.62M` vs. `2.70M`）超越 `SC@20` **`+8.41%`**。

进一步，表 4.13 使用冻结的 `all-MiniLM-L6-v2` 编码器直接从 `MMLU-Pro`（160 题）真实输出文本的表征空间检验协作冗余度：

**表 4.13：`MMLU-Pro`（160 题）真实智能体发言矩阵的冗余度与单位调用信息密度检验**

| 对比方法 | 平均发言数 / 题 | 峰值两两相似度 `max_cos` ↓ | **单位调用有效语义秩 `EffRank/N` ↑** | Eval Token | Acc\* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ARG-Designer` (Native) | `3.16` | `0.9130` | `0.7539` | `1.92M` | `70.62%` |
| `ARG-Designer + OrthoMask` | `3.00` | `0.9192` | `0.7413` | `1.79M` | `74.38%` |
| **`OrthoDAG` (Ours)** | **`2.00`** (`-36.7%`) | **`0.8880`** | **`0.7849`** (`+4.1%` / `+5.9%`) | **`1.23M`** (`-35.9%`) | **`75.00%`** |

*(注\*：表 4.13 为保存全部智能体逐句发言文本而在 $\tau=1.0$ 下独立重跑的实测日志，因此单次准确率较表 4.2 存在正常采样波动，但三组方法的相对排序与 Token 降幅与主实验高度一致。)*

相较原生 `ARG-Designer` 及叠加 `OrthoMask` 的变体，`OrthoDAG` 将单题平均发言次数精简 **`36.7%`** 至 `2.00` 句、推理 Token 压缩 **`35.9%`** 至 `1.23M`，同时压低峰值两两余弦相似度（`max_cos = 0.8880`），使单位调用有效语义秩比例（`EffRank/N`）提升至 **`0.7849`**（相对提升 `+4.1%–5.9%`），从实测输出层面印证了“少而精”的高信息密度协作效应。

---

### 4.4.6 难度自适应行为、代表性拓扑案例与错误归因（RQ5）

#### （1）任务复杂度自适应规模与 5 域真实拓扑案例
图 4.10 展示了 `OrthoDAG` 在跨领域推理中随任务难度变化的团队规模分布：在阅读理解与综合知识问答（`HotpotQA` `2.00`、`MMLU-Pro` `2.01`）上自动收敛为紧凑双人异构组以剔除冗余对话；在中等复杂度编程集（`MBPP+` `3.45`）上依据题目结构动态分配 `2–5` 人；在多步代数推演（`AQuA-RAT` `4.04`）与复杂算法合成（`HumanEval+` `4.22`）上自动扩编为 4 人以上正交分工团队，且全量 996 题零重复。进一步分析可见，在 `MMLU-Pro` 与 `HotpotQA` 的紧凑双人组中，生成器并非机械按学科名称匹配，而是倾向于构造“结构化/逻辑推演 + 批判/知识核验”的认知功能互补对（如 `HotpotQA` 上 `Mathematician → Knowledgeable Expert` 精确匹配率达 `77.8%`，`Critic → Mathematician` 达 `64.0%`）。表 4.14 与图 4.11 给出了 5 个基准上的真实拓扑对照案例。

![图 4.10：跨 5 域角色零冗余消除与任务难度自适应团队规模分布](../figures/fig_role_specialization_heatmap.png)

**表 4.14：5 大基准真实代表性拓扑对照案例（原生 `ARG-Designer` 失败 vs. 本文 `OrthoDAG` 通过）**

| 基准 | 真实题号 / 任务主题 | 原生 `ARG-Designer` 拓扑（失败） | **本文 `OrthoDAG` 拓扑（通过）** | 协作机理剖析 |
| :--- | :--- | :--- | :--- | :--- |
| `MBPP+` | `Mbpp/130` (`max_occurrences`) | `5× Bug Fixer`（`4/5` 重复） | `Programming Expert → {Bug Fixer, Algorithm Designer, Project Manager}` | 消除 5 倍同质克隆，4 正交角色协同通过 `80×` 边界测试 |
| `HumanEval+` | `HumanEval/120` (`maximum`) | `Algorithm Designer → Programming Expert → Algorithm Designer`（缺测试员） | `Programming Expert → {Project Manager → Algorithm Designer, Test Analyst}` | 自动引入 `Test Analyst` 捕获边界条件异常 |
| `AQuA-RAT` | `aqua_236`（组合计数，选 3 根巧克力总价 > \$4） | `3× Critic, Knowledgeable Expert, Mathematician`（`3×` 重复，误答 `D=66`） | `Critic → Mathematician → Programmer → Economist`（4 节点零重复，答对 `C=46`） | 消除 3 倍同质批判克隆，协同符号推导、程序验算与金额核算一次算准 |
| `MMLU-Pro` | `mmlu_pro_52`（幂级数收敛） | `4× Critic`（`3/4` 同质重复） | `Critic → Historian`（2 节点，人数 `-50%`） | 以极简“批判–补充”异构双人组替代 4 人同质回音室 |
| `HotpotQA` | `hotpotqa_105`（多跳外交驻地问答） | `Critic, Critic, Critic, Knowledgeable Expert, Mathematician`（`3×` 重复，过度质疑拒答） | `Mathematician → Economist`（2 节点，人数 `-60%`） | 消除 3 倍同质批判节点引发的过度拒答，以精简异构双人组准确抽取目标实体 |

![图 4.11：OrthoDAG 跨难度自适应拓扑四域案例对照（HotpotQA · MBPP+ · AQuA-RAT 实测全记录）](../figures/fig10_case_orthodag_topconf.png)

#### （2）细粒度错误分析（Error Analysis）
为客观刻画方法的真实能力边界，我们对代表性代码与多跳问答基准上的全部失败样本进行了细粒度归因，发现错误集中于三类机制：
1. **多跳问答短语边界近命中（Span Boundary Near-Miss）**：在 `HotpotQA` 全部 `57/160` 道精确匹配（EM）失分题中，多达 **`29` 题（`50.9%`）** 的 Token F1 已达 `≥ 0.50`（例如 `hotpotqa_163` 中 `Mathematician → Knowledgeable Expert` 组合获得 `F1 = 0.91`，多跳推理链完全正确，仅因参考答案 `"United States presidential election of 2016"` 首部冠词或修饰语边界的细微差异未计入精确匹配），说明超半数 EM 失分源于严格字符串边界而非协作拓扑失效；
2. **极简压缩下的偶发专长遗漏（Over-Compression Specialist Omission）**：在剩余真实推理失败样本中，压缩至 2 节点偶尔会省略关键领域背景专家（如 `hotpotqa_47` 需检索剧作家出生年份 `"1887"`，本文在统一 5 角色池下压缩得到的 2 节点组合 `Mathematician → Economist` 未能命中，而保留历史背景专家的 3 节点原生基线组合 `Historian → Doctor → Critic` 成功作答），与第 4.4.5 节揭示的紧凑规模权衡一致；
3. **代码极端边界用例未覆盖（Corner-Case Gap）**：在 `HumanEval+`（Base `91.13%` vs. Plus `87.10%`）与 `MBPP+`（Base `91.42%` vs. Plus `76.92%`）上，约 `4.0%–14.5%` 的样本已通过全部公开基础单测，却在 `80×` 压力测试的极端输入（如超大整数、空容器、浮点精度边界）下暴露逻辑缺陷，表明仅靠公开断言测试反馈尚难覆盖全部隐含边界，未来可结合自动化边界用例生成进一步增强。

#### （3）全量 996 题四象限结果转移与难度体制分层分析
为进一步解构多智能体协作的净收益来源，我们对全量 **5 域 996 道留出测试题**统计了 `OrthoDAG` 相对同温单模型 `Vanilla`（$\tau=1.0$）及原生 `ARG-Designer` 的四象限结果转移矩阵（`C→C` 稳定保真、`W→W` 共同失败、`W→C` 纠错救回、`C→W` 协同误伤），并按“简单体制（`Vanilla` 答对，`n=709`）”与“高难体制（`Vanilla` 答错，`n=287`）”进行分层对照（表 4.15 与图 4.12）。

**表 4.15：全量 5 域 996 题四象限结果转移统计（`OrthoDAG` vs. 同温 `Vanilla` $\tau=1.0$ / 原生 `ARG-Designer`）**

| 基准（题数） | `C→C` (保真) | `W→W` | **`W→C` (救回 ↑)** | **`C→W` (误伤 ↓)** | **净救回 ($\Delta$ 题)** | 救回率 / 误伤率 | **救回 / 误伤比** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HumanEval+` (124) *(vs. Vanilla)* | `97` | `8` | **`11`** | `8` | `+3` | `57.89%` / `7.62%` | `1.38×` |
| `MBPP+` (338) *(vs. Vanilla)* | `231` | `69` | **`29`** | `9` | `+20` | `29.59%` / `3.75%` | **`3.22×`** |
| `AQuA-RAT` (214) *(vs. Vanilla)* | `165` | `19` | **`28`** | **`2`** | **`+26`** | `59.57%` / **`1.20%`** | **`14.00×`** |
| `MMLU-Pro` (160) *(vs. Vanilla)* | `105` | `36` | **`18`** | **`1`** | **`+17`** | `33.33%` / **`0.94%`** | **`18.00×`** |
| `HotpotQA` EM (160) *(vs. Vanilla)* | `85` | `51` | **`18`** | `6` | `+12` | `26.09%` / `6.59%` | **`3.00×`** |
| **全量 996 题合并 *(vs. Vanilla)*** | **`683`** | `183` | **`104`** | **`26`** | **`+78`** | **`36.24%` / `3.67%`** | **`4.00×`** |
| **全量 996 题合并 *(vs. 原生 `ARG-Designer`)*** | **`711`** | `185` | **`76`** | **`24`** | **`+52`** | **`29.12%` / `3.27%`** | **`3.17×`** |

![图 4.12：全量 5 域 996 题四象限转移（W→C 救回 vs. C→W 误伤）及简单/高难双体制分层对比](../figures/fig_quadrant_difficulty.png)

结果表明：在全量 996 题上，`OrthoDAG` 相对同温 `Vanilla` 救回 **`104` 题**而仅误伤 `26` 题（总救回/误伤比 **`4.00×`**，`MMLU-Pro` 达 `18.00×`、`AQuA-RAT` 达 `14.00×`）；在简单体制（`n=709`）上保真度达 **`96.33%`**（显著优于原生 `ARG-Designer` 的 `92.24%`），在高难体制（`n=287`）上错题救回率达 **`36.24%`**（领先原生基线 `+8.01%`）。

---

## 4.5 两类拓扑优化范式跨章综合对比与本章小结

为系统阐明第三章（固定规模在线剪枝 `SparoDAG`）与第四章（动态规模离线偏好生成 `OrthoDAG`）的技术互补边界，表 4.16 给出了两类范式在同一 5 域 996 题严格基准上的全景对比与工程选型指南。

**表 4.16：第三章（`SparoDAG`）与第四章（`OrthoDAG`）两类多智能体通信拓扑优化范式全景对比**

| 对比维度 | 第三章：`SparoDAG`（固定规模在线剪枝） | 第四章：`OrthoDAG`（动态规模离线偏好生成） |
| :--- | :--- | :--- |
| **建模范式** | 给定 $N$ 名专家池，一次性预测整张有向邻接矩阵 | 动态自适应人数 $n \in [N_{\min}, N_{\max}]$，自回归逐步选人并连边 |
| **核心模块体系** | `TCGM` + `CADD` + `CE-GRPO` + `AGPP` | `TopoCov (BiDAG-Attn + OrthoProj)` + `Bal-GraphDPO` + `LexPref-Pool` + `OrthoMask` |
| **稀疏与降本机理** | 连续无环边稀疏 + `AGPP` 物理跳过孤立节点 + 领域锚点 | `OrthoProj` 覆盖早停 + `OrthoMask` 硬正交无放回（`0/996` 零重复） |
| **5 域 996 题 EM / F1** | `77.99%` / `80.46%`（超越全部外部基线） | **`79.09%` / `81.82%`**（**5 域全部单域第 1**） |
| **5 域精确均 Token** | `1.49M`（较 `G-Designer` 省 `60.4%`） | **`1.33M`**（$T=3$ 对齐 `1.40M`，全场 MAS 最低） |
| **双强推理底座验证** | `qwen-plus` `91.94%` (`+4.04%`)；`DeepSeek-V4.1-Flash` `73.96%` (`+2.36%`, API `-51.9%`) | `qwen-plus` `90.32%` (`+6.45%`)；`DeepSeek-V4.1-Flash` `79.59%` (`+3.26%`, 省 `32.1%`) |
| **生成器参数 / CPU 延迟** | `57,793`（`225 KB`） / `8.02 ms`（`N=100` 单线程） | `2.103M`（对角色池 $|\mathcal{R}|$ 恒定 $O(1)$） / `3.69 ms`（`|R|=100` 为 `6.35 ms`） |
| **对抗容错特点** | `MMLU-Pro` 掉幅仅 `-0.62%`，结构拦截 `70.1%` 卧底 | 攻击态宏平均 `76.66%` 仍超前沿无攻击基线；问答 2 节点受拜占庭 $2f+1$ 下界约束 |
| **最佳适用场景** | 专家池固定、强调极轻量在线快速剪枝与高安全抗卧底隔离 | 任务难度跨度大、角色池动态扩展、追求极致精度与零重复经济协作 |

**本章小结。** 本章面向动态规模自回归多智能体拓扑生成中的前缀拓扑/覆盖失明、节点–边二次梯度失衡与同质角色克隆坍塌三大共性瓶颈，提出了正交信息增益驱动的离线偏好对齐框架 `OrthoDAG`。通过 `TopoCov` 前缀编码、`OrthoMask` 硬正交无放回解码以及 `LexPref-Pool` + `Bal-GraphDPO` 梯度均衡对齐，在 5 域 996 题主实验、20/20 全满消融、全 5 域隐蔽对抗、双强底座迁移、双年 `AIME 25/26` 零样本迁移与 3-Seed 重训稳定性对照上取得全面领先。下一章将把第三章与第四章两大互补引擎集成落地为一体化 Web 评测管理平台 `TopoOpt-MAS`。

---

# 第五章 多智能体通信拓扑自动优化与评测管理平台设计与实现（`TopoOpt-MAS`）

前两章分别从固定规模在线剪枝（`SparoDAG`）与动态规模离线偏好生成（`OrthoDAG`）两个维度验证了有向无环通信拓扑优化在推理精度、Token 经济性与对抗鲁棒性上的显著收益。然而，在实际算法研发与业务交付场景中，仅靠离线命令行脚本难以直观观察不同拓扑引擎的 DAG 结构差异、动态增删专家角色池、安全隔离恶意代码生成以及实时审计多维 API 成本。为此，本章面向专业硕士工程落地需求，设计并实现了多智能体通信拓扑自动优化与评测管理平台 **`TopoOpt-MAS`**，将双范式算法引擎、轻量级训练管理、隔离代码沙箱与安全成本审计封装为一体化 B/S 架构 Web 系统。

## 5.1 系统需求分析

### 5.1.1 功能性需求分析

平台面向三类典型用户角色实施基于角色的访问控制（RBAC）：**系统管理员（`admin`）**负责底座模型配置、专家角色池管理与模型权重发布；**算法研发/评测人员（`researcher`）**负责双引擎推理调试、轻量训练任务提交、安全沙箱校验与隐蔽对抗压测；**只读访客（`viewer`）**可浏览系统总览、拓扑快照与成本审计报表但无权修改系统状态。围绕核心业务闭环，平台梳理出六大功能模块（用例关系见 `图 5.1`）：

1. **模型底座与专家角色池管理**：支持多厂商 OpenAI 兼容模型（`qwen-flash`、`qwen-plus`、`DeepSeek-V4.1-Flash` 等）的接入、参数（温度、最大输出长度、思考开关）配置与启停；支持按领域（`code`、`math`、`qa`）对专家角色执行增删查改（CRUD）与 `384` 维语义向量自动入库，支撑第四章 `OrthoDAG` 的 $O(1)$ 角色池热扩展免重训。
2. **双引擎拓扑推理与 DAG 实时可视化工作台**：输入代码、数学或问答任务查询，支持单独运行或并排对比 `SparoDAG`（平台引擎标识 `DAGMA-EGRPO`）、`OrthoDAG`（平台引擎标识 `DAG-DPO-ARG`）及原生未去重基线；前端实时渲染有向无环节点与边结构、孤立跳过节点标识、零重复角色状态、单题建图延迟与逐轮协作轨迹。
3. **轻量化训练任务与权重版本管理**：统一触发与追踪在线剪枝与纯 CPU 离线偏好对齐训练作业（记录样本量、CPU 耗时、终态损失与收敛曲线 JSON），支持权重版本的冻结、一键发布（`publish`）与回滚切换。
4. **代码安全沙箱执行与单测校验**：自动提取生成代码中的 HumanEval 风格 `>>>` 文档测试与 MBPP+ 风格 `assert` 断言语句，在独立隔离子进程中执行校验，防止无限循环或异常代码阻塞主服务。
5. **隐蔽对抗注入压测**：模拟测试期单节点隐蔽误导攻击（`faulty_agents = 1`），并行对比两类优化引擎与原生基线的污染拦截能力，生成对抗体检记录。
6. **Token 成本审计与操作日志看板**：自动留存每次推理、训练、沙箱校验与对抗压测的操作角色、Prompt/Completion Token、API 调用次数与拦截统计，提供多维审计查询。

> **[插图占位：`图 5.1` `TopoOpt-MAS` 平台核心角色与六大功能模块用例图]**

### 5.1.2 非功能性需求分析

- **低延迟建图响应**：单题 CPU 拓扑生成延迟需控制在 `10 ms` 以内，不成为秒级 LLM API 调用链路的瓶颈；
- **执行隔离与防阻塞安全**：对大模型生成的不可信 Python 代码必须通过独立子进程隔离（`python -I`）配合硬超时强杀（`TimeoutExpired`），确保死循环或恶意脚本 `100%` 终止且主 Web 服务零阻塞；
- **权限边界与数据持久化**：所有写接口须校验请求头 `X-User-Role` 实施 RBAC 拦截（越权统一返回 HTTP `403`）；全部配置、快照与审计记录持久化至轻量关系数据库，支持重启零丢失。

## 5.2 系统总体架构与数据库设计

### 5.2.1 四层 B/S 总体架构设计

`TopoOpt-MAS` 采用清晰的四层 B/S 架构设计（见 `图 5.2`）：
1. **表现交互层（`frontend/`）**：基于原生 HTML5 + CSS3 + 模块化 JavaScript（`index.html`、`styles.css`、`app.js`）构建响应式 Web 控制台，集成交互式 DAG 拓扑图渲染、收敛曲线展示、RBAC 角色切换器与多维成本审计大屏；
2. **异步服务与鉴权层（`backend/app.py`）**：基于 **FastAPI** 提供 17 个标准化 RESTful 接口（涵盖 `/api/health`、`/api/overview`、`/api/models`、`/api/roles`、`/api/infer`、`/api/train`、`/api/checkpoints`、`/api/sandbox/run`、`/api/adversarial/test`、`/api/audit` 等），统一封装 RBAC 权限校验依赖与静态资源托管；
3. **双范式拓扑算法引擎层（`backend/engines.py`）**：以统一适配器接口热插拔集成第三章固定规模剪枝引擎与第四章动态正交生成引擎，输出标准化 `dag_json`（节点列表、有向边、跳过标记、重复计数）与 `trace_json`；
4. **安全沙箱与持久化存储层（`backend/sandbox.py`、`backend/db.py`）**：由隔离式 Python 子进程沙箱承担不可信代码校验，由 SQLite 数据库（`data/topoopt_mas.db`）持久化 6 张核心业务表。

> **[插图占位：`图 5.2` `TopoOpt-MAS` 平台四层 B/S 总体架构图]**

### 5.2.2 数据库概念与逻辑表设计

围绕“模型—角色—训练—权重—推理—审计”全生命周期，平台在 `backend/db.py` 中设计了 **6 张规范化关系数据表**（实体关系见 `图 5.3`，详细表结构汇总见 `表 5.1`），并在系统启动时通过 `init_db()` 自动建表并初始化 3 组主流模型配置与 15 名跨 `code / math / qa` 领域专家角色种子数据。

> **[插图占位：`图 5.3` `TopoOpt-MAS` 核心数据库 E-R 图]**

**表 5.1：`TopoOpt-MAS` 平台 6 张核心数据库表结构汇总**

| 序号 | 数据表名 | 核心字段清单 | 主键与唯一约束 | 业务职责 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `llm_model_config` | `id`, `name`, `provider`, `base_url`, `temperature`, `max_tokens`, `enable_thinking`, `is_active`, `created_at` | `PK(id)`, `UNIQUE(name)` | 管理多模型底座配置与受控采样参数 |
| 2 | `expert_role_pool` | `id`, `domain`, `role_name`, `description`, `embedding_dim` (`384`), `embedding_norm`, `is_anchor`, `created_at` | `PK(id)`, `UNIQUE(domain, role_name)` | 管理分域专家角色库、锚点标记与嵌入元信息 |
| 3 | `train_job` | `id`, `job_name`, `engine`, `domain`, `train_samples`, `status`, `cpu_seconds`, `final_loss`, `curve_json`, `created_at` | `PK(id)` | 记录双引擎轻量化训练作业、CPU 耗时与收敛曲线 |
| 4 | `model_checkpoint` | `id`, `version_tag`, `engine`, `domain`, `param_count`, `is_published`, `is_frozen`, `metrics_json`, `created_at` | `PK(id)`, `UNIQUE(version_tag)` | 管理训练权重版本冻结、发布与历史指标 |
| 5 | `topo_inference_log` | `id`, `engine`, `domain`, `query_text`, `num_nodes`, `num_edges`, `skipped_nodes`, `duplicate_roles`, `latency_ms`, `short_circuit`, `dag_json`, `trace_json`, `created_at` | `PK(id)` | 留存每次拓扑推理的 DAG 快照、跳过/重复统计与延迟 |
| 6 | `cost_audit_record` | `id`, `operator_role`, `action`, `engine`, `domain`, `prompt_tokens`, `completion_tokens`, `api_calls`, `faulty_injected`, `faulty_intercepted`, `detail`, `created_at` | `PK(id)` | 审计多维 Token 成本、API 次数与对抗拦截记录 |

## 5.3 核心功能模块详细设计与实现

### 5.3.1 模型底座与专家角色池管理模块

模型配置接口（`GET/POST/DELETE /api/models`）仅允许 `admin` 角色执行新增与删除操作，防止普通研发人员误改线上受控推理参数（如关闭思考模式 `enable_thinking = 0` 与 `max_tokens = 1000`）。专家角色池接口（`GET/POST/DELETE /api/roles`）按 `domain`（`code`、`math`、`qa`）分组管理自然语言职责描述与领域锚点标记（`is_anchor`）；新增专家角色后系统自动登记其 `384` 维归一化向量属性，第四章 `OrthoDAG` 引擎借助语义内积打分即可在推理期立即纳入新角色而无需重新训练。

> **[插图占位：`图 5.4` 模型底座与专家角色池管理界面截图]**

### 5.3.2 双引擎拓扑推理与 DAG 实时可视化工作台

推理接口 `POST /api/infer` 接收用户指定的拓扑引擎（`SparoDAG` / `OrthoDAG`）、领域与任务查询文本，并支持开启 `compare_baseline = true` 同步运行未去重原生基线对照。引擎前向生成有向无环图后，后端计算节点数、有向边数、物理跳过节点数（`skipped_nodes`）、重复角色数（`duplicate_roles`）与单题毫秒级延迟（`latency_ms`），同步写入 `topo_inference_log` 与 `cost_audit_record`。前端可视化工作台直观绘制节点有向边、高亮锚点与休眠跳过节点，并以对照卡片展示原生基线的同质角色克隆问题。

> **[插图占位：`图 5.5` 双引擎拓扑推理与 DAG 实时可视化工作台界面截图]**

### 5.3.3 轻量化训练任务与权重版本管理模块

训练作业接口（`GET/POST /api/train`）支持研发人员按引擎与领域提交小样本训练任务（如工作一 40 题在线 `CE-GRPO` 或工作二 30 题 `LexPref-Pool` + 纯 CPU `15.36 秒` `Bal-GraphDPO`），并将各步 `dagma_h` / `avg_edges` 或两阶段 `SFT/DPO` 损失轨迹序列化存入 `curve_json` 供前端实时绘制。权重版本管理接口（`GET /api/checkpoints`、`POST /api/checkpoints/{ckpt_id}/publish`）限定仅 `admin` 可执行线上版本发布，自动保证同一引擎同一领域仅存在唯一激活发布版本。

> **[插图占位：`图 5.6` 轻量化训练任务与权重版本管理界面截图]**

### 5.3.4 代码安全沙箱、隐蔽对抗压测与成本审计模块

针对代码生成基准评测中的执行安全风险，`backend/sandbox.py` 实现了轻量级隔离沙箱 `run_in_sandbox()`：首先调用 `extract_internal_tests()` 同步解析 `>>>` 文档测试（自动改写为 `assert (expr) == (expected)`）与 `assert ` 断言语句；随后将待测代码与测试用例写入临时脚本，通过 `subprocess.run([sys.executable, "-I", tmp_path], timeout=timeout_sec)` 在独立隔离模式（禁用用户站点包与环境变量注入）子进程中运行；若触发死循环或挂起，捕获 `subprocess.TimeoutExpired` 立即强杀子进程并返回 `timed_out = True`，同时在 `finally` 块中清理临时文件。

隐蔽对抗压测接口 `POST /api/adversarial/test` 模拟测试期向 1 名工作节点注入误导指令（`faulty_agents = 1`），同步比对双引擎与原生基线的污染拦截结果；成本审计接口 `GET /api/audit` 汇总全部操作记录的 Prompt/Completion Token、API 次数与拦截率，为成本治理提供可追溯依据。此外，平台前端基于 **React 18 + Tailwind CSS v4 + `@xyflow/react` + ECharts** 构建，接入本地 6 大真实基准题库（`HumanEval+`、`MMLU-Pro`、`AQuA-RAT`、`HotpotQA`、`AIME 2025/2026` 与 `GPQA-Diamond`，共 913 道真题），支持实时 `qwen-flash` 分层多智能体协作、标准答案自动判题、历史运行记录回放以及亮/暗双主题一键切换（图 5.1 与图 5.2）。

![图 5.1：TopoOpt-MAS 双引擎实时拓扑工作台（浅色工程模式：6 大真实题库抽取、React Flow 交互式 DAG 画布与标准答案自动判题）](../figures/fig_platform_workbench.png)

![图 5.2：TopoOpt-MAS 双引擎实时拓扑工作台（暗黑极客模式：逐层专家 Trace 耗时瀑布流与 Token 实时审计）](../figures/fig_platform_workbench_dark.png)

## 5.4 系统功能测试与性能测试

### 5.4.1 自动化功能与权限测试

为保证平台各核心链路与安全边界可靠运行，在 `TopoOpt-MAS/tests/test_api_and_sandbox.py` 中基于 FastAPI `TestClient` 与 `pytest` 编写了覆盖全部 6 大模块、RBAC 越权拦截与沙箱超时的 7 组端到端自动化测试。实测执行 `.venv/bin/pytest -q` 全部 **7/7 用例一次性通过（总耗时 `1.06 s`）**，详细结果见 `表 5.2`。

**表 5.2：`TopoOpt-MAS` 平台核心功能与 RBAC / 沙箱自动化测试用例及结果**

| 测试编号 | 测试用例函数 | 覆盖模块与测试场景 | 预期结果 | 实测结果 |
| :---: | :--- | :--- | :--- | :---: |
| TC-01 | `test_health_and_overview` | 健康检查 `/api/health` 与总览 `/api/overview` | 返回 `200`，含 ≥3 模型、≥15 角色与 5 基准 | **通过** |
| TC-02 | `test_rbac_enforcement` | `viewer` 尝试创建角色、`researcher` 尝试建模型 | 越权操作均被 RBAC 拦截，返回 HTTP `403` | **通过** |
| TC-03 | `test_dual_engine_inference_and_baseline_compare` | 双引擎 `/api/infer` 并排对比原生基线 | 双引擎 `duplicate_roles=0`，基线检出重复角色 | **通过** |
| TC-04 | `test_role_hot_expansion_and_cleanup` | `admin` 热新增 `Security Auditor` 角色并清理 | 角色实时入库可查并可干净删除 | **通过** |
| TC-05 | `test_train_and_checkpoint_publish` | 提交 `OrthoDAG` CPU 训练并由 `admin` 发布权重 | 返回 `15.36s` CPU 耗时，权重发布状态更新 | **通过** |
| TC-06 | `test_sandbox_pass_and_infinite_loop_kill` | 正常 `>>>` + `assert` 代码通过；`while True` 死循环强杀 | 正常用例 `is_solved=True`（提取 2 条测试）；死循环 `0.6s` 超时强杀 `timed_out=True` | **通过** |
| TC-07 | `test_adversarial_injection` | 数学域单节点隐蔽注入（`faulty_agents=1`） | 双优化引擎成功拦截污染源，原生基线未拦截 | **通过** |

### 5.4.2 建图性能与安全沙箱压力测试

结合第三、四章纯 CPU 实测建图基准与平台沙箱运行数据，`表 5.3` 汇总了平台核心性能与安全隔离指标。可见双拓扑引擎均达到个位数毫秒级建图响应（相对秒级外部 LLM 推理开销占比不足 `0.2%`），且隔离沙箱能够可靠阻断死循环代码对主服务的阻塞风险。

**表 5.3：`TopoOpt-MAS` 平台建图延迟与安全沙箱压力测试结果**

| 测试维度 | 测试配置 | 实测指标 | 是否达标 |
| :--- | :--- | :--- | :---: |
| `SparoDAG` CPU 建图延迟 | $N = 5 \to 100$ 单线程前向建图 | `0.41 ms` ($N=5$) → **`8.02 ms`** ($N=100$) | 达标（`< 10 ms`） |
| `OrthoDAG` CPU 建图延迟 | 角色池 $|\mathcal{R}| = 5 \to 100$，$O(1)$ 参数恒定 | **`3.69 ms`** ($|\mathcal{R}|=5$) → **`6.35 ms`** ($|\mathcal{R}|=100$) | 达标（`< 10 ms`） |
| 离线偏好对齐 CPU 训练耗时 | 30 题偏好池，40 轮（25 SFT + 15 DPO）纯 CPU | **`15.36 s`**（零 GPU 依赖） | 达标 |
| 沙箱死循环拦截与主服务隔离 | `while True: pass`，硬超时 `0.6 s`，`python -I` 隔离 | **`100%` 超时强杀**，临时文件自动清理，主服务零阻塞 | 达标 |
| 全量端到端 API 回归套件 | `pytest` 7 组全链路用例（含 RBAC 与沙箱） | **`7 / 7` 全通过**，总耗时 **`1.06 s`** | 达标 |

## 5.5 本章小结

本章面向多智能体通信拓扑优化算法的工程化落地需求，设计并实现了四层 B/S 架构的 `TopoOpt-MAS` 评测管理平台。平台通过 6 张规范化 SQLite 数据表与 17 个 FastAPI 接口统一纳管多模型底座、可热扩展专家角色库、双范式拓扑推理可视化、轻量级训练与权重发布、子进程隔离代码安全沙箱、隐蔽对抗压测与多维度 Token 成本审计，并通过 7 组端到端自动化测试与毫秒级 CPU 性能压测验证了系统的稳定性与工程实用价值。

---

# 第六章 总结与展望

## 6.1 工作总结

本文围绕大语言模型多智能体系统中“**通信拓扑高成本、双向环路噪声传染、自回归角色克隆坍塌与工程评测工具缺位**”四大核心问题，完成了从**固定规模在线图剪枝（第三章 `SparoDAG`）**、到**动态规模离线偏好生成（第四章 `OrthoDAG`）**、再到**一体化 Web 评测管理平台实现（第五章 `TopoOpt-MAS`）**的完整理论与工程闭环，主要成果总结如下：

1. **在固定规模在线剪枝方向，提出了 `SparoDAG` 框架（第三章）**：融合任务条件化图调制（`GATv2` + 层间零初始化 `FiLM`）、非对称双投影与 $s=N$ 尺度 `DAGMA` 连续无环正则、无价值网络的同题反事实边级策略优化（`CE-GRPO`）以及锚点保护的活跃子图物理剪枝（`AGPP`），从机理上破除了双向环路回音室与“图稀疏但节点照常全员调用”的伪稀疏瓶颈。在 5 域 996 道留出测试题上取得 `77.99%` EM / `80.46%` F1（全量 996 题相对同源 `G-Designer` 配对 Bootstrap $p < 0.0001$），平均 Token 压降至 `1.49M`（较主流可学习基线节省 `32.3%–64.6%`），在 `MMLU-Pro` 10 方法隐蔽卧底攻击下掉幅全场最小（`-0.62%`）并自动拦截 `70.1%` 污染触发。
2. **在动态规模自回归生成方向，提出了 `OrthoDAG` 框架（第四章）**：针对固定人数边界以及自回归建图中的前缀失明、节点–边二次梯度失衡与同质角色克隆问题，设计了结合前沿感知双向有向图注意力与 Tikhonov–Cholesky 可微正交投影的 `TopoCov` 前缀编码器（参数量相对角色池规模 $|\mathcal{R}|$ 保持 $O(1)$ 恒定），在静态角色能力子空间上证明同质克隆的正交覆盖增益严格为零并导出硬正交无放回解码掩码 `OrthoMask`，在零外部题增量下通过字典序双轨偏好池与节点–边均衡配比（$\alpha=0.5$，梯度比由 `9.2×` 压至 `1.1×`）实现纯 CPU `15.36 秒` 离线偏好对齐。在同 5 域 996 题评测床上实现 5 域全部单域第 1（`79.09%` EM / `81.82%` F1，$p < 0.0001$）、全场多智能体最低实测 Token（`1.33M`）与严格零角色重复（`0/996`），并在 `qwen-plus`（`+6.45%`）、`DeepSeek-V4.1-Flash`（Strict Plus `79.59%`，`+3.26%` 且省 `32.1%` Token）、`AIME 2025/2026`（`+10.00%`）及 `HumanEval+` 3-Seed 重训对照（`87.37% ± 0.38%` vs. `84.95% ± 1.01%`）上全面胜出。
3. **在工程落地方向，设计与实现了 `TopoOpt-MAS` 评测管理平台（第五章）**：采用四层 B/S 架构集成双范式拓扑优化引擎、6 张规范化 SQLite 数据表、17 个 FastAPI 接口、RBAC 三角色权限控制、基于 `python -I` 超时强杀的子进程代码安全沙箱、隐蔽对抗压测与多维成本审计大屏，通过 `7/7` 端到端自动化测试与个位数毫秒级 CPU 建图性能验证，打通了算法创新到工程交付的最后一公里。

## 6.2 工作展望

受限于当前实验设定与时间精力，本文工作仍有以下三个值得深入拓展的后续方向：

1. **异构多模型家族的联合拓扑–模型路由**：当前实验令同一协作团队内的所有专家节点共享同一底座 LLM（如全员 `qwen-flash` 或全员 `qwen-plus`）。未来可将模型规格、推理成本与专家角色共同编码为联合语义表示，融入 $O(1)$ 点积打分空间，实现“轻量模型初稿 + 强推理模型关键节点审查”的异构协同路由，进一步推高性价比帕累托前沿。
2. **离线轻量先验与执行期动态拓扑自修复结合**：当前两类框架均在推理前一次性生成固定或按轮采样的通信拓扑，尚未在执行中途依据单测失败反馈或节点高分歧信号动态增补仲裁专家。结合第四章揭示的拜占庭 $2f+1$ 容错权衡，将“离线高效正交建图”与“在线分歧触发轻量仲裁/早停”结合为分层编排范式，是迈向高可靠 Agentic OS 的重要路径。
3. **面向长程工具调用与仓库级软件工程的平台演进**：未来可将 `TopoOpt-MAS` 平台进一步对接外部代码仓库、终端工具调用与多租户分布式集群调度，拓展至 `SWE-bench`、`GAIA` 等超长程真实智能体评测任务中。

---

## 参考文献

[1] Wei J, Wang X, Schuurmans D, et al. Chain-of-thought prompting elicits reasoning in large language models[C]//Advances in Neural Information Processing Systems (NeurIPS), 2022.

[2] Wang X, Wei J, Schuurmans D, et al. Self-consistency improves chain of thought reasoning in language models[C]//International Conference on Learning Representations (ICLR), 2023.

[3] Du Y, Li S, Torralba A, et al. Improving factuality and reasoning in language models through multiagent debate[C]//International Conference on Machine Learning (ICML), 2024.

[4] Hong S, Zhuge M, Chen J, et al. MetaGPT: Meta programming for a multi-agent collaborative framework[C]//International Conference on Learning Representations (ICLR), 2024.

[5] Wu Q, Bansal G, Zhang J, et al. AutoGen: Enabling next-gen LLM applications via multi-agent conversation[C]//Conference on Language Modeling (COLM), 2024.

[6] Liu Z, Zhang Y, Li P, et al. A dynamic LLM-powered agent network for task-oriented agent collaboration (DyLAN)[C]//Conference on Language Modeling (COLM), 2024.

[7] Zhuge M, Wang W, Kirsch L, et al. GPTSwarm: Language agents as optimizable graphs[C]//International Conference on Machine Learning (ICML), 2024.

[8] Zhang G, Yue Y, Li Z, et al. Cut the crap: An economical communication pipeline for LLM-based multi-agent systems (AgentPrune)[C]//International Conference on Learning Representations (ICLR), 2025.

[9] Wang Z, Mao S, Wu W, et al. AgentDropout: Dynamic agent elimination for token-efficient and high-performance LLM-based multi-agent collaboration[C]//Annual Meeting of the Association for Computational Linguistics (ACL), 2025.

[10] Zhang G, Yue Y, Sun X, et al. G-Designer: Architecting multi-agent communication topologies via graph neural networks[C]//International Conference on Machine Learning (ICML), 2025.

[11] Zhang G, Niu L, Fang J, et al. Multi-agent architecture search via agentic supernet (MaAS)[C]//International Conference on Machine Learning (ICML), 2025.

[12] Ke Z, Jiao A, et al. MAS-ZERO: Designing multi-agent systems with zero supervision[C]//NeurIPS Workshop on Scalable and Efficient Agents (Oral), 2025.

[13] Li Z, et al. ARG-Designer: Autoregressive graph generation for multi-agent communication topology design[C]//AAAI Conference on Artificial Intelligence (Oral), 2026.

[14] Jiang Y, et al. GTD: Guided graph diffusion for multi-agent communication topology design[C]//Annual Meeting of the Association for Computational Linguistics (ACL), 2026.

[15] Chen H, et al. TopoDIM: Topology-aware dynamic interaction modeling for multi-agent systems[C]//Findings of the Association for Computational Linguistics (ACL Findings), 2026.

[16] Brody S, Alon U, Yahav E. How attentive are graph attention networks? (GATv2)[C]//International Conference on Learning Representations (ICLR), 2022.

[17] Perez E, Strub F, De Vries H, et al. FiLM: Visual reasoning with a general conditioning layer[C]//AAAI Conference on Artificial Intelligence, 2018.

[18] Zheng X, Aragam B, Ravikumar P K, et al. DAGs with NO TEARS: Continuous optimization for structure learning[C]//Advances in Neural Information Processing Systems (NeurIPS), 2018.

[19] Bello K, Aragam B, Ravikumar P. DAGMA: Learning DAGs via M-matrices and a log-determinant acyclicity characterization[C]//Advances in Neural Information Processing Systems (NeurIPS), 2022.

[20] Shao Z, Wang P, Zhu Q, et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (GRPO)[J]. arXiv preprint arXiv:2402.03300, 2024.

[21] Rafailov R, Sharma A, Mitchell E, et al. Direct preference optimization: Your language model is secretly a reward model[C]//Advances in Neural Information Processing Systems (NeurIPS), 2023.

[22] Pal A, Karkhanis D, Dooley S, et al. Smaug: Fixing failure modes of preference optimisation with DPO-Positive (DPOP)[J]. arXiv preprint arXiv:2402.13228, 2024.

[23] Mitchell E. A note on DPO with noisy preferences & relationship to IPO (cDPO)[R]. Stanford University Technical Note, 2023.

[24] Liu J, Xia C S, Wang Y, et al. Is your code generated by ChatGPT really correct? Rigorous evaluation of large language models for code generation (EvalPlus)[C]//Advances in Neural Information Processing Systems (NeurIPS), 2023.

[25] Wang Y, Ma X, Zhang G, et al. MMLU-Pro: A more robust and challenging multi-task language understanding benchmark[C]//Advances in Neural Information Processing Systems (NeurIPS), 2024.

[26] Ling W, Yogatama D, Dyer C, et al. Program induction by rationale generation: Learning to solve and explain algebraic word problems (AQuA-RAT)[C]//Annual Meeting of the Association for Computational Linguistics (ACL), 2017.

[27] Yang Z, Qi P, Zhang S, et al. HotpotQA: A dataset for diverse, explainable multi-hop question answering[C]//Empirical Methods in Natural Language Processing (EMNLP), 2018.

[28] Reimers N, Gurevych I. Sentence-BERT: Sentence embeddings using Siamese BERT-networks[C]//Empirical Methods in Natural Language Processing (EMNLP), 2019.

[29] Lamport L, Shostak R, Pease M. The Byzantine generals problem[J]. ACM Transactions on Programming Languages and Systems, 1982, 4(3): 382–401.

[30] Li G, Hammoud H A A K, Itani H, et al. CAMEL: Communicative agents for "mind" exploration of large language model society[C]//Advances in Neural Information Processing Systems (NeurIPS), 2023.

[31] Qian C, Liu W, Liu H, et al. ChatDev: Communicative agents for software development[C]//Annual Meeting of the Association for Computational Linguistics (ACL), 2024.

[32] Shen X, Liu Y, Dai Y, et al. Understanding the information propagation effects of communication topologies in LLM-based multi-agent systems (EIB-Learner)[J]. arXiv preprint arXiv:2505.23352, 2025.

[33] Wang Y, et al. AnyMAC: Cascading flexible multi-agent collaboration via next-agent prediction[C]//Empirical Methods in Natural Language Processing (EMNLP), 2025.

[34] Cang Z, et al. Graph-GRPO: Stabilizing multi-agent topology learning via group relative policy optimization[J]. arXiv preprint arXiv:2603.02701, 2026.

[35] Jiang E H, Li L, Sun R, et al. Agent Q-Mix: Selecting the right action for LLM multi-agent systems through reinforcement learning[J]. arXiv preprint arXiv:2604.00344, 2026.

[36] Suwannapichat P, Changaival B, Wu C, et al. Reward-guided autoregressive graph generation for efficient multi-agent communication topology design (RGA-Designer)[J]. arXiv preprint arXiv:2608.20099, 2026.

---

## 致 谢

时光荏苒，转眼间硕士研究生阶段的学习即将画上句号。值此学位论文定稿之际，谨向所有给予我悉心指导、热情帮助与真诚关怀的师长、同学与家人致以最诚挚的谢意。

首先，衷心感谢我的指导教师在课题选题、实验设计、论文撰写以及工程系统落地全过程中给予的耐心指引与严格把关。老师严谨治学的学术态度与敏锐的前沿洞察力使我受益匪浅。其次，感谢课题组各位同门在日常讨论、实验复现与平台测试阶段提供的宝贵建议与协助。最后，深深感谢我的父母与家人一直以来在生活与精神上的无条件支持，你们的鼓励是我不断前行的最大动力。

---

## 攻读硕士学位期间取得的研究成果

1. **学术论文（工作一，对应第三章）**：`SparoDAG` — 基于连续无环约束与反事实边级策略优化的多智能体有向无环拓扑剪枝方法（在投/整理中）。
2. **学术论文（工作二，对应第四章）**：`OrthoDAG` — 面向正交信息增益与梯度均衡偏好对齐的多智能体有向无环拓扑自回归生成方法（在投/整理中）。
3. **工程软件产出（对应第五章）**：多智能体通信拓扑自动优化与评测管理平台 `TopoOpt-MAS`（FastAPI + SQLite + 隔离式代码安全沙箱 + 双范式拓扑可视化 Web 系统）。
