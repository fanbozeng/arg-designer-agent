# EXP-13：Pure30 第 2 轮 checkpoint 的 MMLU-Pro 实测

## 代码与分支

- 分支：`exp/dag-dpo-v2-pref-aug`
- 基线提交：`a91f0a0`
- 训练代码：当前工作区 `experiment/train_dag_dpo.py` 与 EXP-12 的分层批次设置。
- 评测代码：`experiment/run_mmlu_pro_checkpoint_eval.py`。

## 数据与 checkpoint

- 训练数据：本地缓存 `results/pilot_dag_dpo_mmlu_pro/cold_start_pool.pt`，30 个原始任务。
- 任务切分：随机种子 42，24 个训练任务、6 个验证任务，与 EXP-12 相同。
- 测试集：仓库 `load_benchmark("mmlu_pro")` 的 160 道 held-out 题。
- EXP-12 没有保存中间轮权重。本次先用本地缓存重训 all_losses、seed=42 的配置，SFT 5 轮、DPO 2 轮，并保存第 2 轮 checkpoint。训练不调用 API。
- 训练配置：`lr_sft=3e-4`、`lr_dpo=5e-5`、`beta=0.15`、`lam_pop=0.5`、`alpha_dpo=1.0`、`alpha_mle=0.1`、batch size 8。DPO 使用主轨与辅轨全部偏好对，批次按 EXP-12 的固定分层方法构造。
- 本地句向量模型：`sentence-transformers/all-MiniLM-L6-v2`，从缓存加载。

## 答题模型与评测参数

- API 模型：`qwen-flash`
- `BASE_URL` 与密钥从本地环境读取，不写入文档或代码。
- Temperature：1.0；thinking：关闭；最大生成长度：1000 tokens。
- 随机种子：42；batch size：4；按现有评测程序运行 MMLU-Pro 答题与判分。
- 预计费用约 ¥1，实际调用数、Token 与费用按程序日志和服务账单记录。

## 流程与输出

1. 从本地缓存训练并保存第 2 轮 checkpoint。
2. 检查 checkpoint、160 题切分与本地编码器的预检，只允许 0 API 调用。
3. 对 160 题运行一次答题评测，保存逐题预测、拓扑节点数、准确率与 Token。
4. 与 EXP-01 的 75.62% 和旧 v2 的 74.38% 比较，并计算逐题诊断 C。

- checkpoint：`results/tier2_mmlu_pro_strong/pure30_epoch2_checkpoint.pt`
- 评测输出：`results/tier2_mmlu_pro_strong/pure30_epoch2_eval/`
- 逐题记录：`pure30_mlefix_mmlu_pro_per_task.json`
- 汇总：`pure30_mlefix_mmlu_pro_summary.json`
- 诊断 C：`pure30_mlefix_vs_exp01_diagnosis_c.json`

## 目的与判读

EXP-12 的第 2 轮验证采样平均为 3.11 个节点，90 次采样中 50 次生成了 3–5 个节点。6 道验证题上的主轨偏好准确率为 50%，不足以判断答题能力是否改善。本次实测检查第 2 轮扩编能否在完整 160 题上提高准确率，同时报告节点数与 Token，避免把节点变多本身当作性能提升。

## 状态

方案经用户确认后已执行。训练在本地缓存完成，训练 API 调用为 0；评测前预检也为 0 次 API 调用。160 题答题评测完成，共调用 API 1,232 次，耗时 2,808.7 秒，总计 2,061,692 tokens。服务账单未从本地程序读取，费用以服务商账单为准。

第 2 轮验证集采样平均节点数为 3.27。完整测试集上结果如下。

| 指标 | 第 2 轮模型 |
| --- | ---: |
| 准确率 | 76.25%（122/160） |
| 平均节点数 | 3.35 |
| 平均边数 | 2.35 |
| 总 Token | 2,061,692 |
| API 调用 | 1,232 |

相较 EXP-01 的 75.62%，高 0.63 个百分点；相较旧版 v2 的 74.38%，高 1.87 个百分点。与 EXP-01 的 160 题逐题对齐全部成功。诊断 C 中，EXP-01 用 3–5 节点答对而本模型用 2 节点答错的题有 5 道；本模型用 2 节点答对而 EXP-01 用 3–5 节点答错的题有 3 道。扩编到 3–4 节点的题有 56 道，其中相较 EXP-01 救回 3 道、丢掉 3 道。

因此第 2 轮模型确实在完整测试集上超过了两个已记录基线，但优势相对 EXP-01 只有 1 道题（0.63 个百分点）。这是单次 160 题评测，不能据此断言稳定提升；扩编也没有带来相对 EXP-01 的净救回，新增节点的主要已见结果是成本增加和题目间结果互有胜负。
