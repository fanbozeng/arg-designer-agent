# EXP-09 MMLU-Pro 加权 MLE 与 Warm-Start 饱和诊断

## 实验版本与状态

- 分支：`exp/dag-dpo-v2-pref-aug`
- 基线提交：`a91f0a0`
- 当前状态：代码和方案已准备，等待审阅后运行本地训练。
- 本次只使用本地缓存，不调用云端 API，也不调用答题模型。

## 数据集与切分

- 原始冷启动池：`results/pilot_dag_dpo_mmlu_pro/cold_start_pool.pt`，30 道训练题。
- 合成冷启动池：`results/tier2_mmlu_pro_strong/synth_cold_start_pool.pt`，30 道训练题。
- 两个诊断组分别使用原始 30 题池，以及原始与合成合并的 60 题池。
- 每组按题目和固定随机种子 42 切为 80% 训练、20% 验证。验证题不进入 SFT 或 DPO 更新。
- 拓扑概率与离线节点分布使用 `../GDesigner/datasets/mmlu_pro/mmlu_pro_200.jsonl` 的后 160 道题。只生成图，不运行多智能体答题。
- 题目嵌入使用本地缓存的 `sentence-transformers/all-MiniLM-L6-v2`。

## 模型与训练设置

- 图策略：`ARGDesigner`，结构解码开启，CPU，随机种子 42。
- Warm-Start：5 epochs，学习率 `3e-4`。
- DPO：10 epochs，学习率 `5e-5`，`beta=0.15`，`lam_pop=0.5`，`alpha_dpo=1.0`。
- MLE 锚定：按偏好对 `pair.weight` 加权，`alpha_mle=0.1`。
- 偏好对：主轨 `w_main=1.0`，辅轨 `w_aux=0.1`，训练集 DAG 拓扑序增广 3 种。
- 验证指标：`val_pair_acc`、`val_main_acc`、`val_chosen_delta`，在任务级留出的验证偏好对上计算。
- 本次不计算 MMLU-Pro 准确率，不重跑答题评测。

## 保存产物

- 汇总与逐题概率：`results/tier2_mmlu_pro_strong/mle_warmstart_fix_diagnostic.json`
- 两组模型 checkpoint：`results/tier2_mmlu_pro_strong/v2_mlefix_original30_checkpoint.pt` 与 `results/tier2_mmlu_pro_strong/v2_mlefix_merged60_checkpoint.pt`
- 上述结果目录为本地实验产物，不入库。

## 实验目的

检验按偏好权重缩放 MLE 锚定并降低其系数、缩短并减小 Warm-Start 学习率后，Warm-Start 和 DPO 两个阶段的第 3 步 `P(STOP)` 是否改善；同时检查 160 道测试题上的 2/3/4/5 节点采样分布，以及两个训练池的任务级验证偏好指标。

已有偏好对审计显示，合并池 59 对 Pass/Pass 辅轨的 `G+` 并非全是 2 节点：其加权节点总量为 2 节点 `2.644`、3 节点 `0.200`。原始 30 题池也有 3 节点 Pass/Pass 正图。诊断会同时报告这组分布。
