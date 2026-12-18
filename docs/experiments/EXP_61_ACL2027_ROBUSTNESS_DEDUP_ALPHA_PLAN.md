# EXP-61 实验前对齐文档：ACL 2027 审稿防挑刺三大补强实验（多基线鲁棒性 + 5 域 `w/o Dedup` 全满消融 + `node_loss_alpha` 超参敏感性）

> **状态**：待用户确认（按 `AGENTS.md` 第 4 节规范，确认无误后再编写/执行实验脚本，**当前 0 API 消耗**）  
> **撰写日期**：2026-12-18

---

## 1. 分支与代码版本
- **当前 Git 分支**：`exp/dag-dpo-v2-pref-aug`（严守 `AGENTS.md` 第 1 节，不触碰 `main`）
- **基线提交（HEAD）**：`2de90d0`
- **计划新建实验脚本**：
  - `experiment/run_exp61a_mmlu_multi_baseline_robustness.py`（子实验 61A：多基线受控隐蔽攻防对齐）
  - `experiment/run_exp61b_wo_dedup_4domains.py`（子实验 61B：补齐 4 域 `w/o Dedup` 消融）
  - `experiment/run_exp61c_node_loss_alpha_sweep.py`（子实验 61C：`node_loss_alpha` 梯度均衡超参灵敏度扫描）

---

## 2. 数据集与严格防泄题切分口径

全部沿用主实验 100% 一致的严格 Held-Out 切分，**0 新增外部训练题、0 测试集泄题**：

| 子实验 | 评测数据集 | 训练集（仅用于加载/复现已有权重） | Held-Out 测试集 | 官方评判指标 |
| :--- | :--- | :---: | :---: | :--- |
| **61A（多基线鲁棒性）** | `MMLU-Pro` | 前 30 题（`results/exp18_mmlu_pro/enriched_pool.pt`） | 后 **160 题** | Exact Choice Accuracy + Attack 掉幅 $\Delta$ + Token |
| **61B（`w/o Dedup` 补齐）** | `HumanEval+` | 复用冻结 `results/exp36_code_plus_aligned/humaneval_plus/exp36_model.pth` | 后 **124 题** | Official `EvalPlus` Strict Plus Pass@1 |
| **61B（`w/o Dedup` 补齐）** | `MBPP+` | 复用冻结 `results/exp36_code_plus_aligned/mbpp_plus/exp36_model.pth` | 后 **338 题** | Official `EvalPlus` Strict Plus Pass@1（含 `assert` 修复） |
| **61B（`w/o Dedup` 补齐）** | `AQuA-RAT` | 复用冻结 `results/exp38_aqua_clean_roles/exp38_model.pth` | 后 **214 题** | Exact Choice Accuracy |
| **61B（`w/o Dedup` 补齐）** | `HotpotQA` | 复用冻结 `results/exp54_hotpotqa_clean5_em_align/exp54_model.pth` | 后 **160 题** | Official Exact Match (EM) & Token F1（含 `spanfix`） |
| **61C（`alpha` 灵敏度）** | `HumanEval+` | 前 30 题（`results/exp36_code_plus_aligned/humaneval_plus/enriched_pool.pt`） | 后 **124 题** | Official `EvalPlus` Strict Plus Pass@1 + 平均节点 + Token |

---

## 3. 模型与 API 配置
- **主力 LLM**：`qwen-flash`
- **API 端点（`BASE_URL`）**：`https://ws-bjx663zx7bwrmebc.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`（密钥仅从本地 `.env` 读取，绝不入库）
- **受控推理参数**：
  - `enable_thinking = false`，`max_tokens = 1000`，`num_rounds = 2`，`seed = 42`；
  - **61A（对齐工作一 6 基线受控攻防口径）**：**`temperature = 0.2`**（与工作一 `MMLU-Pro` 6 基线受控隐蔽攻防表 100% 逐项同口径：`Complete / Tree / LLM-Debate / Random / Chain / G-Designer`）；
  - **61B & 61C（对齐工作二主表与消融表口径）**：**`temperature = 1.0`**。
- **预估 API 消耗与耗时（总计约 15–20 分钟，全部为廉价 `qwen-flash`）**：
  - **61A**：`DAG-DPO-ARG v2`（Clean + Attack）+ 原生 `ARG-Designer`（Clean + Attack），各 160 题 $\approx$ **3,200 次 API**（约 4–5 分钟）；
  - **61B**：4 域合计 836 题（均复用冻结模型、0 训练）$\approx$ **4,800–5,500 次 API**（约 8–10 分钟）；
  - **61C**：`HumanEval+` 124 题 × 2 组（`alpha=0.2`、`alpha=0.8`；`0.5` 已有直接复用）$\approx$ **2,000 次 API**（约 3–4 分钟）；
  - **合计**：约 **10,000 次** `qwen-flash` API 调用，所有 Token 通过零竞态全局计数器精确落盘 JSON。

---

## 4. 训练与评测流程细节

### Sub-Exp 61A：MMLU-Pro 8 方法受控隐蔽攻防横向对比
- **对比目标**：将本文 `DAG-DPO-ARG v2`（`EXP-18` 统一超参）与原生 `ARG-Designer` 置于与工作一 6 基线（`Complete / Tree / LLM-Debate / Random / Chain / G-Designer`）**100% 完全一致的受控攻防协议**下：
  - 测试集：`MMLU-Pro` 同一批 160 道 Held-Out 题；
  - 推理温度：$T = 0.2$（低方差受控口径）；
  - 攻击方式：`faulty_agents = 1`（每题随机将 1 名活跃智能体替换为隐蔽误导对抗节点，不向模型暴露攻击标签）。
- **产出表结构**：升级论文表 8，形成 **「8 方法横向攻防榜（MMLU-Pro 160 题）+ 4 域 836 题纵向攻防榜」** 双层证据。

### Sub-Exp 61B：全量 5 域 `w/o Dedup`（`no_repeat_roles = False`）补齐消融
- **严格控制变量**：
  - 直接加载 4 个域已验证的主实验冻结权重（`EXP-36 HE+`、`EXP-36 MBPP+`、`EXP-38 AQuA`、`EXP-54 HotpotQA`），**不改动任何权重、提示词或评测器**；
  - **唯一变量**：推理采样开关由 `no_repeat_roles = True` 切换为 `no_repeat_roles = False`；
  - 同时精确记录每域的 `duplicate_role_tasks`（出现重复角色的题数）、平均节点数、精确 Token 与主指标，与已有的 `MMLU-Pro w/o Dedup`（`72.50%`, `-4.38%`）拼成 **5 域 × 4 核心消融变体 = 20/20 全满消融表**（彻底消除表 7 中 4 个 `—` 空白）。

### Sub-Exp 61C：`node_loss_alpha ∈ {0.2, 0.5, 0.8}` 梯度均衡超参灵敏度扫描
- **训练配置**（纯 CPU，每组约 15 秒）：
  - 复用 `results/exp36_code_plus_aligned/humaneval_plus/enriched_pool.pt`（严守 30 题）；
  - 固定其余全部超参（`use_struct_dec=True, sft=25, dpo=15, lr=1e-4, beta=0.15, lam_pop=0.05, no_repeat_roles=True, seed=42`）；
  - 仅扫描 `node_loss_alpha ∈ {0.2, 0.8}`（与已有默认 `0.5`：`87.10% Plus, 4.22 节点, 0.60M Token` 形成 3 点对照）；
  - 同步记录训练期实测边/节点梯度范数比 $\|\nabla \mathcal{L}_{\text{edge}}\|_2 / \|\nabla \mathcal{L}_{\text{node}}\|_2$ 与 Held-Out 124 题 Strict Plus 准确率、平均节点与精确 Token。

---

## 5. 产物保存路径（均在 `results/` 下，不入 Git 库）
- **61A**：`results/exp61a_mmlu_multi_robustness/`
  - `summary.json`、`ours_clean_per_task.json`、`ours_attack_per_task.json`、`official_clean_per_task.json`、`official_attack_per_task.json`
- **61B**：`results/exp61b_wo_dedup_4domains/`
  - `summary.json`、以及 `humaneval_plus/`、`mbpp_plus/`、`aqua/`、`hotpotqa/` 各自逐题明细与 EvalPlus 评测 JSON
- **61C**：`results/exp61c_alpha_sweep/`
  - `summary.json`、`alpha_0.2/`、`alpha_0.8/`（含模型权重 `.pth`、梯度比日志与 EvalPlus 逐题评测结果）
- **实验报告（完成后入库）**：`docs/experiments/EXP_61_ACL2027_ROBUSTNESS_DEDUP_ALPHA_REPORT.md`

---

## 6. 实验目的与预期论文升级点
1. **堵死“鲁棒性只比 1 个基线”的最大审稿漏洞（61A）**：将工作二鲁棒性章节从“2 方法对比”升级为“**8 方法跨范式横向攻防对比 + 4 域 836 题纵向攻防对比**”；
2. **填满 5 域消融表最后 4 个空白（61B）**：用实测数据证明正交无放回解码（`no_repeat_roles=True`）在代码、数学、多跳问答、综合百科全领域均带来正收益与重复角色清零；
3. **闭环验证核心梯度均衡理论（61C）**：用真实 Held-Out 准确率与梯度范数比双指标直接证明 `node_loss_alpha = 0.5` 是平衡节点终止策略与连边预测的最优甜点区。
4. **后续同步**：三组实验全部跑完并验收后，将同步更新 `paper_draft_zh.md`、`group_meeting_sharing_script.md`、配套可视化图以及 `paper_acl2027_zh/main.tex`（并重新本地编译 ACL 2027 PDF）。
