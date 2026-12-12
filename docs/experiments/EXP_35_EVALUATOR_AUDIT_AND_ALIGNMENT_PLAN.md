# EXP-35: 工作一 vs 工作二 5 大数据集验证逻辑审计与全量口径统一方案

## 1. 逐行源码审计结论：到底哪些数据集的验证方式不一致？

我们逐行比对了工作一（`GDesigner/experiments/run_dagma_grpo.py`、`run_strict_vanilla_cot.py`）与工作二（`arg-designer-agent/experiment/run_unified_5benchmarks.py`）对全部 5 个数据集的加载、答案提取与判分代码，结论如下：

| 数据集（Held-out 题数） | 数据文件与划分 | 答案提取与判分逻辑 | 工作一 (`GDesigner`) vs 工作二 (`arg-designer-agent`) | **是否需要重跑？** |
| :--- | :--- | :--- | :--- | :---: |
| **`MMLU-Pro`** (160) | 同一份 `mmlu_pro_200.jsonl[40:]` | `extract_choice_letter` 精确匹配 `A-J` | **100% 完全一致** | **不需要** |
| **`AQuA`** (214) | 同一份 `aqua_test.jsonl[40:]` | `extract_choice_letter` 精确匹配 `A-E` | **100% 完全一致** | **不需要** |
| **`HotpotQA`** (160) | 同一份 `hotpotqa_200.jsonl[40:]` | `normalize_answer` + `hotpot_f1_em` 逐字相同 | **100% 完全一致**（仅此前表格汇报 EM vs F1 侧重不同，`EXP-30/31` 已补齐双指标） | **不需要** |
| **`HumanEval+`** (124) | 同一份 `get_human_eval_plus()[40:]` | **训练期 (40题)** 均用 Base；**测试期 (124题)** 工作一用官方 `evalplus.evaluate` (Base + 80× Plus)，工作二此前仅用 `PyExecutor` 跑 Base | **仅测试期验证方式不一致** | **建议重跑测试期** |
| **`MBPP+`** (338) | 同一份 `get_mbpp_plus()[40:]` | **训练期 (40题)** 均用 Base；**测试期 (338题)** 工作一用官方 `evalplus.evaluate` (Base + 80× Plus)，工作二此前仅用 `PyExecutor` 跑 3 条 Base assertion | **仅测试期验证方式不一致** | **建议重跑测试期** |

> **核心发现（非常省心）**：
> 1. **5 个数据集里，只有 `HumanEval+` 和 `MBPP+` 的测试期验证方式不同**；`MMLU-Pro`、`AQuA`、`HotpotQA` 三域的判分代码逐字一致，**完全不用重跑**！
> 2. 即使是 `HumanEval+` 和 `MBPP+`，**训练期（前 40 题）两仓库也完全一致**（`GDesigner/experiments/run_dagma_grpo.py:148-152` 同样用 Base `PyExecutor` 算训练奖励），因此**不需要重新训练任何模型（0 训练 API）**，只需复用已训练好的权重重跑测试期并送官方 `evalplus.evaluate`！
> 3. 之所以不能直接对旧结果本地重评，是因为此前 `EXP-22`（消融）和 `EXP-23B`（鲁棒性）的 `*_per_task.json` 只存了 `acc / num_nodes / tokens`，未保存模型生成的原始代码字符串。

---

## 2. 若重跑 `HumanEval+` & `MBPP+` 测试期，需要跑哪些？花多少钱？

由于 **`EXP-18` (Full v2) Clean** 已经在 `EXP-33` 跑完官方 Strict Plus（`MBPP+ 71.89%`, `HumanEval+ 81.45%`），如果要把工作二全部核心实验（主实验对比 + 消融 + 鲁棒性）**100% 统一到官方 Strict `EvalPlus Plus` 口径**，只需补跑以下 **6 组纯测试推理**（每组覆盖 `124 + 338 = 462` 题，0 训练 API）：

| 模块 | 待补跑组别 | 题数 (`HE+` + `MBPP+`) | 平均节点 | 预计 API 调用 | 预计 Token | 预计费用 (RMB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. 主实验基线** | 官方原生 `ARG-Designer` Clean | 462 | ~3.5 | ~3,700 | ~2.7M | ~¥3.0 |
| **2. 消融实验 (`EXP-22`)** | `w/o M1`（1D GRU） | 462 | ~2.5 | ~2,700 | ~1.9M | ~¥2.1 |
| **2. 消融实验 (`EXP-22`)** | `w/o M2`（仅 SFT） | 462 | ~2.0 | ~2,300 | ~1.5M | ~¥1.7 |
| **2. 消融实验 (`EXP-22`)** | `w/o Enriched Pool`（3 模板） | 462 | ~2.3 | ~2,600 | ~1.8M | ~¥2.0 |
| **3. 鲁棒性 (`EXP-23B`)** | `EXP-18 (Full v2)` Attack (`faulty=1`) | 462 | ~2.0 | ~2,300 | ~1.5M | ~¥1.7 |
| **3. 鲁棒性 (`EXP-23B`)** | 官方原生 `ARG-Designer` Attack (`faulty=1`) | 462 | ~3.5 | ~3,700 | ~2.7M | ~¥3.0 |
| **合计（6 组全量）** | **主表 + 消融 + 鲁棒性 100% 统一** | **2,772 题次** | — | **~17,300 次** | **~12.1M** | **约 ¥12–14 元** |

- **预计总耗时**：约 **25–35 分钟**（并发 6，每组约 4–6 分钟 + 本地 `evalplus.evaluate` 约 3 分钟）。
- **额外收益**：一次评测同时产出 **Base Pass@1** 和 **Strict Plus Pass@1** 两个官方数字，并且把每组的完整生成代码 `samples.jsonl` 永久保存，以后任何时候复核都是 0 API！

---

## 3. 两种决策方案对比（供拍板）

### 方案 A（强烈推荐）：花 ~¥13 元、30 分钟，一次性跑完上述 6 组 Strict `EvalPlus Plus`
- **优点**：
  - **彻底消灭“两把尺子”**：整篇大论文从头到尾——工作一、工作二主表、消融表、鲁棒性表——**全部 100% 统一官方 Strict `EvalPlus Plus`**，审稿人挑不出任何口径瑕疵，你自己看表也彻底清爽！
  - **风险极低**：在 `MBPP+`（338 大样本）上我们已经实测 `EXP-18 (71.89%) > 官方原生 (70.71%) > 工作一 (70.12%)`，且消融与鲁棒性在 80× 严格边界用例下通常差距更有说服力。
  - **绝不覆盖旧数据**：全部存放在全新目录 `results/exp35_evalplus_full/`，支持每 20 题断点续跑与进度实时打印。
- **注意点（提前透明告知）**：
  - 在 `HumanEval+`（124 小样本）上，`EXP-18` Strict Plus 是 `81.45%`（101/124），与工作一里原版 `ARG-Designer` (`81.45%`) 持平；重跑的 3 个消融和鲁棒性在 `HumanEval+` 上由于随机采样（`T=1.0`）可能存在 1–2 题（±0.8%–1.6%）波动，属于正常实验现象。

### 方案 B（零费用）：不重跑消融和鲁棒性
- **做法**：工作二内部表（主表、消融、鲁棒性）全部保留 Base 口径；仅在跨工作 12 方法总表中使用 `EXP-33` 测出的 Strict Plus 数字，并加注说明两表尺子不同。
- **缺点**：大论文里同时出现两套 `HumanEval+` / `MBPP+` 数字（比如工作二章写 `84.62%`，总表写 `71.89%`），读者和盲审专家容易困惑、追问。

---

## 4. 工程实施规范（若批准方案 A）

1. **零训练、零覆盖**：
   - 复用现有 `results/exp18_*/enriched_pool.pt` 和 `results/exp23b_official_native/` 训练权重（0 训练 API）；
   - 新建独立脚本 `experiment/run_exp35_evalplus_alignment.py`，输出隔离在 `results/exp35_evalplus_full/<group>/`。
2. **断点续跑与进度监控**：
   - 每完成 20 题立刻落盘 `samples.jsonl` 并打印进度、累计 Token 与耗时；
   - 全部完成后自动调用官方 `evalplus.evaluate` 统一打出每组的 **Base Pass@1** 与 **Strict Plus Pass@1**，汇总写入 `results/exp35_evalplus_full/summary.json` 及报告 `docs/experiments/EXP_35_EVALPLUS_FULL_REPORT.md`。
