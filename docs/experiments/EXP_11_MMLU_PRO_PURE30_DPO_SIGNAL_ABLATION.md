# EXP-11：pure30 训练信号与 DPO 停止策略消融

## 当前版本

- 分支：`exp/dag-dpo-v2-pref-aug`
- 基线提交：`a91f0a0`
- 使用工作区当前的 pure30 MLE/Warm-Start 修复代码；正式运行前记录代码状态与配置哈希。
- 当前 pure30 checkpoint：`results/tier2_mmlu_pro_strong/v2_mlefix_original30_checkpoint.pt`

## 数据与切分

- 数据池：`results/pilot_dag_dpo_mmlu_pro/cold_start_pool.pt`，原始 30 个任务。
- 固定任务级切分：随机种子 42，24 个训练任务、6 个验证任务，与既有诊断相同。
- MMLU-Pro 160 题测试集不参与本轮模型/超参选择。
- 验证输出只在 6 个留出任务上计算偏好指标和拓扑生成分布。

## 目的

区分三种机制对停止概率及角色坍缩的影响：DPO 整体更新、Pass/Pass 节俭辅轨、正图 Warm-Start。零 API 成本，不生成答案、不调用远端评测模型。

## 对照组

所有组固定相同初始化、训练/验证任务、随机种子及 SFT 设置，DPO 统一使用 10 epochs、`lr=5e-5`、`beta=0.15`、`lam_pop=0.5`、`alpha_dpo=1.0`、`alpha_mle=0.1`、batch size 8。

| 组别 | 训练变化 |
| --- | --- |
| 当前策略对照 | SFT 5 epochs、`lr=3e-4`；全部 Pass/Fail 与 Pass/Pass 偏好对，`w_main=1.0`、`w_aux=0.1` |
| 仅 Warm-Start | 保持相同 SFT，不执行 DPO |
| 无节俭辅轨 | 在当前策略对照上移除 Pass/Pass 偏好对，仅用 Pass/Fail 对做 DPO |
| 辅轨减半 | 保留全部偏好对，将 `w_aux` 从 0.1 降至 0.05 |

当前策略对照需用相同实现重新跑，以记录每轮状态；既有 checkpoint 与诊断文件作为复核基准。

## 每轮记录与判据

- 每个 DPO epoch 记录训练 pair accuracy、验证 `val_pair_acc`、`val_main_acc`、`val_chosen_delta`。
- 在 6 个验证任务的缓存 task embedding 上固定生成随机种子，记录第 3 步 `P(STOP)`、2/3/4/5 节点数、各位置角色分布。
- 对照各组变化，判断哪一种移除/减弱后能降低验证集上的 STOP 偏置并减少 Historian 集中，同时不损害验证主轨排序。
- 这些指标用于机制筛选，不代表 MMLU-Pro 测试准确率。160 题测试集保留作之后独立评估。

## 产物与费用

- 结果 JSON：`results/tier2_mmlu_pro_strong/pure30_signal_ablation/`
- 保存每组逐 epoch 验证指标、验证任务拓扑记录和训练配置；权重仅本地保存。
- API 调用：0；云端费用：0。

## 运行状态

用户审阅方案后，四组本地训练均已完成。命令为 `PYTHONPATH=. ../GDesigner/.venv/bin/python experiment/run_pure30_signal_ablation.py`，API 调用数为 0。每组从同一随机种子初始化，在相同 24/6 任务切分上运行。验证拓扑为每个留出任务固定随机种子采样一次，共 6 题。

最终验证拓扑与偏好指标如下。

| 条件 | 第 3 步 P(STOP) 均值 / 中位数 | 2 / 3 / 4 / 5 节点数 | 平均节点数 | val_pair_acc | val_main_acc | chosen_delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 当前策略对照 | 0.825 / 0.841 | 5 / 1 / 0 / 0 | 2.17 | 0.625 | 0.500 | -0.600 |
| 仅 Warm-Start | 0.605 / 0.609 | 3 / 1 / 2 / 0 | 2.83 | — | — | — |
| 移除 Pass/Pass 辅轨 | 0.268 / 0.270 | 1 / 1 / 0 / 4 | 4.17 | 0.500 | 0.500 | -1.908 |
| Pass/Pass 权重减半 | 0.829 / 0.841 | 5 / 1 / 0 / 0 | 2.17 | 0.500 | 0.500 | -0.850 |

移除辅轨组的 `val_pair_acc` 和 `chosen_delta` 只在正确性主轨验证对上计算，其他 DPO 组的总 `val_pair_acc` 和 `chosen_delta` 包含两类验证对，不能直接横向比较。`val_main_acc` 使用同一主轨口径。

正确性主轨有 8 对、权重和为 8.0。节俭辅轨有 32 对、原权重和为 1.618，减半后为 0.809。当前对照和辅轨减半的 STOP 分布接近，移除辅轨则使策略明显扩编，表明 Pass/Pass 信号在这个切分和种子下强烈影响停止行为。无辅轨组扩编到平均 4.17 个节点，但 `chosen_delta` 更差，验证偏好准确率没有提升，因此不能把扩编直接视为改善。

代码按 mini-batch 的权重和归一化每批 DPO 与 MLE 损失，再对每批执行一次优化更新。按训练时相同随机顺序重建，原辅轨在每个 batch 归一化损失中的平均权重占比约为 25%，辅轨减半后仍约为 19%。因此 `w_aux=0.1` 不等于整个训练过程中的有效影响只有主轨的十分之一，辅轨样本数量和 batch 归一化也在决定其影响。

Warm-Start 的验证 STOP 均值为 0.605，DPO 对照结束后升到 0.825。移除辅轨会让 STOP 降至 0.268。DPO 影响方向取决于偏好对组成，当前结果支持“辅轨对停机有约束”的解释，不能据此断言只有辅轨导致先前测试集节点坍缩。

验证集只有 6 个任务，每题只采样一次，且没有在 MMLU-Pro 160 题上评测准确率。本轮是单种子机制诊断，不支持测试集性能结论。逐 epoch 指标、逐题拓扑和本地 checkpoint 保存在 `results/tier2_mmlu_pro_strong/pure30_signal_ablation/`。
