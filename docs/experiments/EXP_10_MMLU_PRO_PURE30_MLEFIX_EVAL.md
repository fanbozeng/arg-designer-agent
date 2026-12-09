# EXP-10：MMLU-Pro pure30 MLE/Warm-Start 修复版实测

## 代码与分支

- 分支：`exp/dag-dpo-v2-pref-aug`
- 基线提交：`a91f0a0`
- 本地运行代码包含尚未提交的 MLE 加权、Warm-Start 修复及评测记录改动。

## 数据与模型

- 基准：MMLU-Pro，使用仓库 `load_benchmark("mmlu_pro")` 切分。
- 测试集：训练切分之后的 160 题，任务 ID 按原始基准记录对齐。
- 训练池：原始 30 题池，checkpoint 实际训练 24 个任务，另 6 个作验证。
- Checkpoint：`results/tier2_mmlu_pro_strong/v2_mlefix_original30_checkpoint.pt`
- 本地句向量模型：`sentence-transformers/all-MiniLM-L6-v2`，要求从缓存加载。

## 推理配置

- API 模型：`qwen-flash`
- Temperature：1.0
- Thinking：关闭
- 最大生成长度：1000 tokens
- 随机种子：42
- 每批：4 题；每题 2 轮；按评测程序实际调用统计 API 次数和 Token。
- 费用估算：约 ¥1，实际费用以服务商账单为准。

## 评测与输出

- 使用保存的图策略生成每题拓扑，再由既有 MMLU-Pro `TestGraph` 流程答题和判分。
- 输出目录：`results/tier2_mmlu_pro_strong/pure30_mlefix_eval/`
- 逐题文件：`pure30_mlefix_mmlu_pro_per_task.json`，每批结束即写入当前已完成记录。
- 汇总文件：`pure30_mlefix_mmlu_pro_summary.json`
- 与 EXP-01 对齐：`pure30_mlefix_vs_exp01_diagnosis_c.json`
- EXP-01 对照文件：`results/5domain_baseline/argdesigner_mmlu_pro_seed42.json`

## 目标

测量修复版纯 30 题池 checkpoint 的 160 题准确率、平均节点数和总 Token，并与 EXP-01（75.62%）及旧 v2（74.38%）比较。逐题诊断 C 统计 EXP-01 以 3–5 节点答对、当前模型以 2 节点答错的题，以及当前模型扩编到 3–4 节点后的正确、救回和丢分情况。

## 验证

正式评测前运行 Python 语法检查和 `--preflight-only`。预检只加载本地 checkpoint、数据和编码器，不调用 API。
