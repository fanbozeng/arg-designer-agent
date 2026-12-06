# 原版 ARG-Designer 五域基线错题病历本与问题诊断总汇

> **文档定位**：本文件对标 `my-agent-qmix/docs/BASELINE_ERROR_ANALYSIS.md`，系统汇总 **原版 ARG-Designer (`exp/arg-designer-baseline`)** 在对齐五域 **996 道 Held-Out 题**（`qwen-flash`、`seed=42`）上的全部错题分布、跨次重跑稳定性（与 12 月 3 日 `GDesigner/result/sota_extra` 交叉比对）、与严格单 Agent `Vanilla (T=0)` 的**负迁移**统计，以及典型错题明细与 6 大结构性病根，用于直接指导后续创新魔改。

---

## 一、五域错题全景总表（996 题 Held-Out，共错 222 题）

> 交叉比对 **12 月 3 日 (`sota_extra`)** 与 **12 月 6 日 (`exp/arg-designer-baseline`)** 两次独立三阶段运行：
> - **【顽固错题】**：两次独立跑全部做错的题目；
> - **【负迁移 vs Vanilla】**：严格单 Agent `Vanilla (T=0.0)` 本来做对、但进入 ARG-Designer 多智能体反而做错的题目。

| 数据集 | Held-Out 题数 | 准确率 / EM | 错题数 | 顽固错题（两次全错） | 负迁移 vs Vanilla | 平均节点 / 边 | 评测总 Tokens |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **AQuA** | 214 | 88.32% | **25** | **19** (76.0%) | 1 | 3.71 / 2.71 | 2,585,941 |
| **MMLU-Pro** | 160 | 75.63% | **39** | **30** (76.9%) | 4 | 3.98 / 2.98 | 2,675,328 |
| **HotpotQA** | 160 | EM 53.13% / F1 69.23% | **75** *(EM=0)* | **64** (85.3%) | **14** | 4.16 / 3.16 | 3,239,852 |
| **HumanEval+** *(PyExecutor)* | 124 | 89.52% | **13** | **7** (53.8%) | 0 | 4.23 / 3.23 | 764,329 |
| **MBPP+** *(PyExecutor)* | 338 | 79.29% | **70** | **33** (47.1%) | 0 | 4.33 / 3.33 | 1,542,967 |
| **合计** | **996** | — | **222** | **153 (68.9%)** | **19** | 3.71–4.33 | **10,808,417** |

---

## 二、从全量错题中提炼出的原版 ARG-Designer 6 大核心病根

1. **病根 1：100% 退化为单向稀疏树（`Edges == Nodes - 1` 恒成立）**
   - 5 个域共 **996 道题中，100% 的生成图都严格满足 `Edges == Nodes - 1`**（3 节点=2 边、4 节点=3 边、5 节点=4 边），**0 个环路、0 条跨节点验证反馈边**。
   - 自回归逐节点解码器退化为单向链/树，无法实现“写代码 → 执行验证 → 反馈修正”的闭环协作。

2. **病根 2：同质化角色坍缩 + 跨领域角色错配（Role Collapse & Mismatch）**
   - **AQuA（数学应用题）**：25 道错题中有 **11 题（44.0%）连 1 个 `Mathematician` 都没有**，反而由 `Historian` + `Critic` 组合解题（如 `aqua_54`：`['Historian', 'Historian', 'Critic']`）。全集上 `Historian` 出现 197 次，甚至超过 `Mathematician`（134 次）。
   - **HumanEval+ / MBPP+（代码生成）**：出现大量 **5 个完全相同角色堆叠**的极端坍缩（如 `HumanEval/92`、`HumanEval/127`、`HumanEval/163`、`Mbpp/120`、`Mbpp/124`、`Mbpp/133`、`Mbpp/160` 全部生成 `['Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']`）。

3. **病根 3：HotpotQA 严重负增益与“多节点幻觉放大”**
   - HotpotQA 上 ARG-Designer **EM 53.13% / F1 69.23%**，全面低于单 Agent `Vanilla`（EM 56.88% / F1 73.18%）与 `CoT`（EM 58.75% / F1 75.44%），**14 道题属于 Vanilla 本来全对、进 ARG-Designer 反而做错的负迁移**。
   - 按节点数拆解呈现单调退化：**3 节点 EM 60.4% → 4 节点 EM 51.7% → 5 节点 EM 48.7%**（直降 11.7 个百分点），而生成器却把近一半题目（78/160）分配了 5 节点。

4. **病根 4：开放问答“越协作越啰嗦”，EM 格式误杀占错题近半**
   - 在 HotpotQA 的 75 道 EM=0 错题中，**37 题（49.3%）其实 `F1 >= 0.4`**（核心实体/意思已答对，但被多智能体接力改写成完整句或加了冗余修饰词，如 `sovereignty` → `Ethiopian sovereignty`、`Kansas Song` → `Kansas Song (We’re From Kansas)`）；另有 **34 题（45.3%）属于 `F1 == 0.0` 的完全实体漂移/多跳断链**。

5. **病根 5：无难度与代价感知，算力/Token 严重浪费（14.9 倍于 Vanilla）**
   - 五域评测总计消耗 **10,808,417 tokens**（Vanilla 仅 ~72.4 万 tokens）。
   - 在 **MBPP+** 上，56.2% 的题目（190/338）被分配 5 节点，但 5 节点通过率（**80.0%**）与 3 节点（80/338，**80.0%**）完全一致，多出的 2 个节点纯属无效开销。

6. **病根 6：Stage 2 纯正样本 MLE 模仿学习无对比/执行反馈闭环**
   - Cold-Start 仅保存 `is_correct == True` 的图；简单题上 3/4/5 节点常同时做对入库，导致模型系统性高估大拓扑；训练过程**看不到错题负样本、看不到 Token 代价、也看不到代码沙箱执行报错（Traceback）**。

---

## 三、分域典型错题明细记录

### 3.1 AQuA（错 25/214，顽固 19 题，11 题缺失 `Mathematician`）

| 题号 | 性质 | 节点 / 边 | 生成角色序列 | Gold | Pred | 典型错因诊断 |
| :--- | :-: | :-: | :--- | :-: | :-: | :--- |
| `aqua_41` | 顽固 | 4 / 3 | `['Critic', 'Critic', 'Historian', 'Mathematician']` | `A` | `C` | 多 `Critic`/`Historian` 干扰数学建模（泳池注水速率） |
| `aqua_54` | 顽固 | 3 / 2 | `['Historian', 'Historian', 'Critic']` | `D` | `A` | **角色域错配（无数学家）**，纯历史学家+评论家算工程问题 |
| `aqua_64` | 顽固 | 3 / 2 | `['Critic', 'Historian', 'Mathematician']` | `D` | `B` | 排列组合编码计数推理错误 |
| `aqua_69` | 顽固 | 3 / 2 | `['Historian', 'Critic', 'Critic']` | `C` | `D` | **角色域错配（无数学家）**，比例换算出错 |
| `aqua_104` | 顽固 | 3 / 2 | `['Critic', 'Historian', 'Mathematician']` | `A` | `E` | 追及问题时间/距离计算出错 |

### 3.2 MMLU-Pro（错 39/160，顽固 30 题，负迁移 4 题）

| 题号 | 性质 | 节点 / 边 | 生成角色序列 | Gold | Pred | 典型错因诊断 |
| :--- | :-: | :-: | :--- | :-: | :-: | :--- |
| `mmlu_pro_7490` | 顽固 | 5 / 4 | `['Critic', 'Critic', 'Critic', 'Knowlegable Expert', 'Mathematician']` | `A` | `D` | 经济学概念辨析在多 `Critic` 辩论中偏离 |
| `mmlu_pro_10852` | 顽固 | 5 / 4 | `['Critic', 'Critic', 'Knowlegable Expert', 'Knowlegable Expert', 'Mathematician']` | `B` | `H` | 哲学/法学理论题（Rawls）引入无关 `Mathematician` |
| `mmlu_pro_12122` | 顽固 | 3 / 2 | `['Critic', 'Critic', 'Historian']` | `A` | `H` | 电气工程题由 `Historian` + `Critic` 作答 |
| `mmlu_pro_3454` | 顽固 | 5 / 4 | `['Critic', 'Historian', 'Critic', 'Critic', 'Critic']` | `G` | `E` | 遗传学计算题缺乏领域专家，4 个 `Critic` 集体跑偏 |

### 3.3 HotpotQA（EM=0 共 75/160，顽固 64 题，负迁移 14 题）

| 题号 | 性质 | 节点 / 边 | Gold | Pred | EM / F1 | 错因归类 |
| :--- | :-: | :-: | :--- | :--- | :-: | :--- |
| `5a8b2033...5fb3` | 顽固 | 3 / 2 | `shortest player ever to play in the National Basketball Association` | `He is the shortest player ever to play in the NBA` | 0.0 / 0.67 | **啰嗦/格式 EM 误杀**（缩写+整句前缀） |
| `5a716639...e814` | 顽固 | 5 / 4 | `Kansas Song` | `Kansas Song (We’re From Kansas)` | 0.0 / 0.57 | **啰嗦/格式 EM 误杀**（多余括号补充） |
| `5ab2d3df...352c` | 顽固 | 4 / 3 | `sovereignty` | `Ethiopian sovereignty` | 0.0 / 0.67 | **啰嗦/格式 EM 误杀**（多加修饰词） |
| `5a8325b3...b18f` | 顽固 | 5 / 4 | `Kathryn Jean Martin` | `Kathy Sullivan` | 0.0 / 0.00 | **多跳实体漂移**（5 节点信息传递失真） |
| `5abd0120...819b` | 顽固 | 5 / 4 | `Richmond` | `Clarence River` | 0.0 / 0.00 | **多跳实体漂移**（5 节点误选邻近河流） |
| `5ac32b56...c154` | 顽固 | 3 / 2 | `North Avenue at Techwood Drive` | `Atlanta, Georgia` | 0.0 / 0.00 | **粒度偏粗**（答成城市而非具体街道地址） |

### 3.4 HumanEval+（错 13/124，全部列出，顽固 7 题）

| Task ID | 性质 | 节点 / 边 | 生成角色序列 | 错因归类 |
| :--- | :-: | :-: | :--- | :--- |
| `HumanEval/57` | 波动 | 4 / 3 | `['Test Analyst', 'Algorithm Designer', 'Algorithm Designer', 'Algorithm Designer']` | 角色重复（3×Algorithm Designer），单调列表边界处理出错 |
| `HumanEval/65` | 顽固 | 3 / 2 | `['Test Analyst', 'Algorithm Designer', 'Algorithm Designer']` | 逻辑/边界条件错（`shift > len` 反转规则） |
| `HumanEval/92` | 波动 | 5 / 4 | `['Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']` | **5×Bug Fixer 完全坍缩**，布尔/整数类型判断边界出错 |
| `HumanEval/101` | 波动 | 3 / 2 | `['Test Analyst', 'Algorithm Designer', 'Algorithm Designer']` | 字符串分割正则边界处理错误 |
| `HumanEval/109` | 波动 | 5 / 4 | `['Algorithm Designer', 'Bug Fixer', 'Programming Expert', 'Test Analyst', 'Bug Fixer']` | 循环右移有序性判定逻辑错 |
| `HumanEval/110` | 波动 | 3 / 2 | `['Test Analyst', 'Algorithm Designer', 'Algorithm Designer']` | 奇偶交换可行性计数逻辑错 |
| `HumanEval/115` | 顽固 | 3 / 2 | `['Test Analyst', 'Algorithm Designer', 'Algorithm Designer']` | 向上取整/井水抽水次数计算错误 |
| `HumanEval/116` | 顽固 | 3 / 2 | `['Test Analyst', 'Programming Expert', 'Algorithm Designer']` | 二进制 1 的个数排序规则理解偏差 |
| `HumanEval/127` | 顽固 | 5 / 4 | `['Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']` | **5×Bug Fixer 完全坍缩**，区间交集质数判断边界错 |
| `HumanEval/132` | 顽固 | 4 / 3 | `['Test Analyst', 'Algorithm Designer', 'Algorithm Designer', 'Algorithm Designer']` | 嵌套括号深度判定逻辑错（无执行反馈） |
| `HumanEval/145` | 顽固 | 4 / 3 | `['Algorithm Designer', 'Programming Expert', 'Programming Expert', 'Bug Fixer']` | 负数数位和符号规则处理错误 |
| `HumanEval/147` | 波动 | 3 / 2 | `['Test Analyst', 'Project Manager', 'Algorithm Designer']` | 数学模 3 同余组合计数超时或出错 |
| `HumanEval/163` | 顽固 | 5 / 4 | `['Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']` | **5×Bug Fixer 完全坍缩**，`a > b` 与偶数范围边界错 |

### 3.5 MBPP+（错 70/338，顽固 33 题，典型代表）

| Task ID | 性质 | 节点 / 边 | 生成角色序列 | 典型错因归类 |
| :--- | :-: | :-: | :--- | :--- |
| `Mbpp/87` | 顽固 | 3 / 2 | `['Test Analyst', 'Project Manager', 'Algorithm Designer']` | 三字典合并键值覆盖顺序/需求理解偏差 |
| `Mbpp/101` | 顽固 | 4 / 3 | `['Test Analyst', 'Algorithm Designer', 'Algorithm Designer', 'Algorithm Designer']` | 第 k 小元素索引（1-based vs 0-based）边界错 |
| `Mbpp/120` | 波动 | 5 / 4 | `['Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']` | **5×Bug Fixer 坍缩**，负数乘积绝对值/符号处理错 |
| `Mbpp/124` | 顽固 | 5 / 4 | `['Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']` | **5×Bug Fixer 坍缩**，复数幅角精度/象限处理错 |
| `Mbpp/138` | 顽固 | 5 / 4 | `['Bug Fixer', 'Algorithm Designer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']` | 2 的幂次和判定边界错（n=0/奇数） |
| `Mbpp/160` | 顽固 | 5 / 4 | `['Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']` | **5×Bug Fixer 坍缩**，线性丢番图方程无解分支错 |
| `Mbpp/233` | 顽固 | 5 / 4 | `['Algorithm Designer', 'Algorithm Designer', 'Programming Expert', 'Bug Fixer', 'Programming Expert']` | 圆柱侧面积公式/圆周率精度与返回格式不匹配 |

---

## 四、针对上述病根的后续魔改路线图（对应创新点设计）

1. **打破“树状生成 + 角色坍缩”**：引入任务语义条件化的角色多样性约束与非树/反馈边机制（允许 `Solver ↔ Verifier` 闭环），杜绝 `5×Bug Fixer` 或 `Historian` 解数学题。
2. **引入负样本对比与代价感知（RL / DPO / Cost-Aware Reward）**：在图生成训练中同时利用 Cold-Start 的失败负样本与 Token 成本惩罚，解决 `MBPP+` 5 节点冗余与 `HotpotQA` 多节点幻觉放大。
3. **代码执行反馈 & 问答精炼抽取**：代码域接入沙箱 Traceback 反馈闭环；QA 域在聚合节点增加简洁答案规范约束，消除 49.3% 的“啰嗦 EM 误杀”。
