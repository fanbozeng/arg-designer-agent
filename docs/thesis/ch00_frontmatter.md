# 面向高效可靠推理的大语言模型多智能体通信拓扑优化与平台实现

> **学位类型**：电子信息（专业硕士）学位论文初稿  
> **全文结构**：中文摘要 → Abstract → 目录 → 表目录 → 图目录 → 六章正文 → 参考文献 → 致谢 → 攻读硕士学位期间取得的研究成果  
> **数据口径说明**：第三章全部实测指标与配图对齐 `GDesigner/docs/reports/paper_draft_zh_v2.md`，第四章全部实测指标与配图对齐 `arg-designer-agent/docs/reports/paper_draft_zh_v2.md`，第五章全部系统架构、数据表结构、接口与测试用例对齐 `TopoOpt-MAS` 实测代码库。

---

## 摘 要

基于大语言模型（Large Language Models, LLMs）的多智能体系统（Multi-Agent Systems, MAS）通过为不同智能体赋予差异化专家角色并组织多轮交互，在复杂代码生成、多步数学推理与跨文档多跳问答等任务中展现出超越单一模型的群体推理潜力。在这类系统中，决定“派谁参与、谁与谁通信、信息沿何种方向流动以及协作何时终止”的**通信拓扑结构**直接制约着系统的推理准确率、Token 经济开销与对抗安全性。然而，现有多智能体拓扑设计方法在面对大规模实际部署时普遍面临四重共性瓶颈：其一，固定模板或稠密可学习拓扑引入大量双向环路回音室与冗余上下文；其二，整图级粗粒度强化学习奖励归因方差大，且“图稀疏但全员照常调用”的伪稀疏执行使边剪枝无法转化为真实开销降幅；其三，动态自回归建图范式采用扁平一维序列编码，缺乏前缀图结构与能力覆盖感知，在离线偏好对齐中易受 $O(n)$ 节点项与 $O(n^2)$ 连边项的二次梯度失衡影响，且无约束采样频繁诱发同质角色克隆与强底座负迁移；其四，学术研究原型与工程实践脱节，缺乏支持双范式拓扑引擎、安全沙箱代码校验、隐蔽对抗压测与成本审计的一体化管理平台。

围绕上述科学与工程问题，本文按照“**固定规模在线图剪枝 → 动态规模离线偏好生成 → 一体化评测管理平台落地**”的技术主线开展系统研究，主要研究内容与成果如下：

1. **提出了面向固定规模专家池的连续无环约束与反事实边级剪枝框架 `SparoDAG`（第三章）**。针对任务条件化建图中的双向环路与信用分配难题，设计了任务条件化图调制模块（两层 `GATv2` 与层间零初始化 `FiLM`）、连续无环有向解码模块（非对称发送/接收双投影与 $s=N$ 尺度 `DAGMA` 连续无环正则，理论证明其 M-矩阵全局稳定性）、无价值网络的成本感知反事实边级策略优化模块（同题 $K=4$ 组采样下以条件均值差估计单边因果优势）以及锚点保护的活跃子图物理剪枝模块（直接物理跳过孤立节点，打通稀疏度至真实 API/Token 降本的闭环）。在涵盖代码、跨学科、数学与多跳问答的 5 大基准 996 道严格留出测试题上，`SparoDAG` 取得 5 域宏平均 `77.99%` EM / `80.46%` F1（全量 996 题相对同源 `G-Designer` 配对 Bootstrap $p < 0.0001$），平均推理 Token 压降至 `1.49M`（较主流可学习基线节省 `32.3%–64.6%`），在 `MMLU-Pro` 10 方法隐蔽卧底攻击中掉幅最小（`-0.62%`）并自动拦截 `70.1%` 污染源触发。
2. **提出了面向动态规模团队的正交信息增益与梯度均衡自回归拓扑生成框架 `OrthoDAG`（第四章）**。针对固定规模剪枝仍需预设人数 $N$ 的边界以及自回归生成的克隆坍塌与梯度失衡问题，设计了融合前沿感知双向有向图注意力与 Tikhonov–Cholesky 可微正交子空间投影的前缀编码器（参数量相对角色池规模 $|\mathcal{R}|$ 保持 $O(1)$ 恒定），从几何上证明同质克隆的正交信息增益严格为零并据此导出正交无放回解码掩码；在离线对齐端构建零外部题增量的字典序双轨偏好池，并通过节点–边均衡配比（$\alpha=0.5$，将共享编码器上的梯度范数比由 `9.2×` 压至 `1.1×`）与 `DPOP-cDPO` 正样本防偏移保护实现纯 CPU `15.36 秒` 离线训练。在同一 5 域 996 题评测床上，`OrthoDAG` 实现 5 域全部单域最优（宏平均 `79.09%` EM / `81.82%` F1，相对 `ARG-Designer` 全量配对 Bootstrap $p < 0.0001$）、全场多智能体最低实测 Token（`1.33M`）与严格零角色重复（`0/996`），并在 `qwen-plus`（`+6.45%`）、`DeepSeek-V4.1-Flash`（`+3.85%` 且省 `32.1%` Token）及双年竞赛数学 `AIME 2025/2026`（`+10.00%`）上展现出显著泛化优势。
3. **设计与实现了多智能体通信拓扑自动优化与评测管理平台 `TopoOpt-MAS`（第五章）**。采用四层 B/S 架构（Web 交互层 + FastAPI 异步服务与 RBAC 鉴权层 + 双范式热插拔拓扑引擎层 + 子进程安全沙箱与 SQLite 持久化层），设计 6 张核心关系数据表与 17 个 RESTful 接口，完整落地模型底座与专家角色池热扩展、双引擎 DAG 实时可视化推理对比、轻量化训练与权重版本发布、基于 `python -I` 子进程超时强杀的代码安全沙箱、隐蔽对抗压测与多维度 Token 成本审计功能，并通过自动化端到端功能测试（`7/7` 用例全通）与毫秒级建图性能压测验证。

**关键词**：大语言模型；多智能体系统；通信拓扑优化；有向无环图；反事实强化学习；正交子空间投影；偏好对齐；评测管理平台

---

## Abstract

Multi-Agent Systems (MAS) powered by Large Language Models (LLMs) achieve remarkable reasoning and programming capabilities through role specialization and multi-round collaboration. Within such systems, the **communication topology**—which governs agent recruitment, directed message routing, and termination—fundamentally determines reasoning accuracy, token efficiency, and adversarial robustness. However, existing automated topology optimization paradigms suffer from four intertwined bottlenecks: (1) dense or cyclic communication graphs induce echo chambers and heavy token overhead; (2) graph-level reinforcement learning suffers from high credit-assignment variance, while "pseudo-sparse" execution still invokes isolated agents at inference time; (3) autoregressive graph generators rely on flat 1D prefix encodings that ignore DAG structure and capability coverage, encounter quadratic edge-over-node gradient imbalance during offline preference alignment, and collapse into homogeneous role cloning; and (4) research prototypes lack an integrated engineering platform for visualization, sandboxed evaluation, adversarial stress-testing, and cost auditing.

To address these challenges, this thesis establishes an end-to-end research and engineering progression from **fixed-scale online pruning**, to **dynamic-scale offline preference-aligned generation**, and finally to a **full-stack management platform**:

1. **`SparoDAG` for Fixed-Scale Online Acyclic Pruning (Chapter 3).** We introduce Task-Conditioned Graph Modulation (two-layer `GATv2` with zero-initialized `FiLM`), Continuous Acyclic Directed Decoding (asymmetric dual projection with $s=N$ `DAGMA` log-determinant regularization), Critic-Free Counterfactual Edge-Level GRPO (estimating per-edge causal advantages from same-query $K=4$ rollouts), and Anchor-Guarded Physical Pruning (physically skipping isolated agents). Across 5 benchmarks (996 strictly held-out tasks), `SparoDAG` achieves `77.99%` macro EM / `80.46%` macro F1 ($p < 0.0001$ vs. `G-Designer`) while cutting average inference tokens to `1.49M` (`32.3%–64.6%` reduction) and automatically intercepting `70.1%` of stealthy adversarial triggers on `MMLU-Pro`.
2. **`OrthoDAG` for Dynamic-Scale Orthogonal Autoregressive Generation (Chapter 4).** To overcome fixed-size constraints and role-cloning collapse, we propose a structural and orthogonal-coverage prefix encoder combining bidirectional DAG attention with differentiable Tikhonov–Cholesky subspace projection (maintaining $O(1)$ parameter complexity with respect to role-pool size $|\mathcal{R}|$). We prove geometrically that homogeneous role cloning yields strictly zero orthogonal coverage gain, motivating a hard without-replacement mask (`OrthoMask`). For offline alignment without extra training queries, we construct a lexicographic dual-track preference pool and gradient-balanced `Bal-GraphDPO` ($\alpha=0.5$, reducing edge-to-node gradient norm ratio from `9.2×` to `1.1×`, training in `15.36s` on CPU). On the same 996 held-out tasks, `OrthoDAG` ranks first on all 5 domains (`79.09%` macro EM / `81.82%` macro F1, $p < 0.0001$ vs. `ARG-Designer`), achieves the lowest MAS token cost (`1.33M`) with zero duplicate roles (`0/996`), and generalizes strongly across `qwen-plus` (`+6.45%`), `DeepSeek-V4.1-Flash` (`+3.85%`, `-32.1%` tokens), and `AIME 2025/2026` (`+10.00%`).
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
  - 3.2 问题概述
  - 3.3 `SparoDAG` 模型整体架构
  - 3.4 实验与分析
  - 3.5 本章小结
- **第四章 基于正交信息增益与偏好对齐的多智能体有向无环拓扑自回归生成（`OrthoDAG`）**
  - 4.1 引言
  - 4.2 `OrthoDAG` 模型整体架构
  - 4.3 实验与分析
  - 4.4 两类拓扑优化范式跨章综合对比与本章小结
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
- `表 3.1` 5 大核心评测基准与双年竞赛数学迁移集统计
- `表 3.2` 第三章对比基线体系与统一受控实验设置
- `表 3.3` 5 大核心基准 996 题主实验准确率对比（`SparoDAG` vs. 14 组基线）
- `表 3.4` 5 大核心基准推理总 Token 逐域精确对比与 996 题 Paired Bootstrap 检验
- `表 3.5` 全量 5 域 996 题严格控制变量消融实验与 5 域真实剪枝案例明细
- `表 3.6` `HumanEval+` 独立 3-Seed 重训稳定性与三大超参数灵敏度扫描
- `表 3.7` `MMLU-Pro` 10 方法隐蔽对抗攻防对比与 $N=5 \to 10 \to 100$ 规模扩展评测
- `表 3.8` 双强推理底座跨模型验证（`DeepSeek-V4.1-Flash` & `qwen-plus`）与 `AIME 25/26` 零样本迁移
- `表 4.1` 第四章 17 组对比基线体系与统一评测口径
- `表 4.2` 5 大核心基准 996 题主实验对比（`OrthoDAG` vs. 17 组基线）
- `表 4.3` 996 题逐题配对统计显著性检验（`OrthoDAG` vs. `ARG-Designer`）
- `表 4.4` 全量 5 域 20 组严格控制变量消融对比（含 `w/o OrthoMask`）
- `表 4.5` 双强推理底座、跨代码数据集与双年竞赛数学 `AIME 25/26` 零样本迁移对比
- `表 4.6` 全量 5 域 996 题隐蔽对抗攻防与 `MMLU-Pro` ($T=0.2$) 8 方法横向对比
- `表 4.7` 3-Seed 重训稳定性双方法对照、超参灵敏度与角色池 $O(1)$ 可扩展性评测
- `表 4.8` 5 大基准真实代表性拓扑对照案例
- `表 4.9` 第三章（`SparoDAG`）与第四章（`OrthoDAG`）两类拓扑优化范式全景对比
- `表 5.1` `TopoOpt-MAS` 平台 6 张核心数据库表结构汇总
- `表 5.2` 平台核心功能与 RBAC / 沙箱自动化测试用例及结果
- `表 5.3` 平台建图延迟与安全沙箱压力测试结果

---

## 图 目 录

- `图 1.1` 本文主要研究内容与三章递进闭环
- `图 1.2` 全文六章组织框架
- `图 3.1` `SparoDAG` 总体方法架构图
- `图 3.2` 5 域与 3 域核心宏平均帕累托效率对比图
- `图 3.3` 5 大基准分域与宏平均 Accuracy vs. Token 气泡图
- `图 3.4` `DAGMA` 无环收敛曲线与 `CE-GRPO` 稀疏化训练动态
- `图 3.5` 真实逐轮协作对话与 `AGPP` 剪枝案例对照（`HumanEval/68` & `MMLU-Pro 7279`）
- `图 3.6` `HumanEval+` 独立 3-Seed 稳定性对比图
- `图 3.7` 三大核心超参数敏感性分析图
- `图 3.8` $N = 5 \to 10 \to 100$ 团队规模可扩展性分析图
- `图 3.9` `MMLU-Pro` 10 方法隐蔽对抗鲁棒性对比图
- `图 4.1` `OrthoDAG` 总体方法架构图
- `图 4.2` 15 组多智能体方法分 5 大基准与宏平均帕累托气泡对比图
- `图 4.3` 全量 5 域 20 组严格控制变量消融对比图
- `图 4.4` 两阶段离线训练收敛轨迹与节点–边梯度均衡诊断（`9.2× → 1.1×`）
- `图 4.5` 全量 5 域隐蔽对抗鲁棒性与 `MMLU-Pro` 8 方法对抗帕累托前沿
- `图 4.6` 跨强底座、跨代码数据集与双年 `AIME` 零样本迁移对比图
- `图 4.7` 3-Seed 稳定性、双超参灵敏度与角色池 $5 \to 100$ 规模扩展四联图
- `图 4.8` 跨 5 域角色零冗余消除与任务难度自适应团队规模图
- `图 4.9` 跨难度自适应四域拓扑案例对照（`HotpotQA` · `MBPP+` · `AQuA-RAT` 四宫格）
- `图 5.1` `TopoOpt-MAS` 平台核心角色与功能用例图
- `图 5.2` `TopoOpt-MAS` 平台四层 B/S 总体架构图
- `图 5.3` `TopoOpt-MAS` 核心数据库 E-R 图
- `图 5.4`–`图 5.7` 平台核心功能界面示意图（底座与角色池、双引擎 DAG 推理工作台、轻量化训练与版本管理、对抗压测与成本审计大屏）
