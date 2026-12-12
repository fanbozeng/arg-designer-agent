# EXP-39 实验方案：原教旨 100% 盲测 `SC@5`（去除 `entry_point` 上帝滤网）`MBPP+` 真理对照实验

## 1. 第一性原理动机（为什么要做真理版 `SC@5`？）

在对 `EXP-34`（复现工作一 `SC@5 = 73.96%`）与 `EXP-36`（本文多智能体 `72.19%`）进行逐题源码审计时，我们发现工作一 `GDesigner/experiments/run_strict_vanilla_cot.py` 中的 `SC@5` 在代码聚合阶段无意间引入了两处**测试集元信息（`rec["entry_point"]`）特权过滤**：

1. **提取期特权（第 80 行）**：`extract_code_for_evalplus(raw, prompt, entry_point)` 在单次回复包含多个代码块时，拿着真值函数名 `entry_point` 精准挑出包含目标函数定义的代码块；而全部多智能体框架只能盲取最后一个代码块。
2. **投票期特权（第 260 行）**：`_canonical_code_key(eval_code, entry_point)` 显式检查 `node.name == entry_point`，将所有函数名不完全一致的候选直接踢出投票池。当 `MBPP+` 题目本身存在拼写错误函数名（如 `count_occurance`、`substract_elements`）时，即便 5 次采样中有 4 次把拼写“修正”成了 `count_occurrence`、只有 1 次保留拼写错误，旧版 `SC@5` 也会凭 `entry_point` 让 **1 票反杀 4 票**——而全部多智能体方法（无此特权）仅在这类拼写题上就吃了 **5 道冤案**。

为还原 **Wang et al. (ICLR 2023) 原教旨 Self-Consistency** 在真正盲测条件下的真实水平，并精确量化 `entry_point` 特权滤网的虚高幅度，特设计本实验（`EXP-39`）。

---

## 2. 实验设计（同一批 5 次采样，0 偏差双口径对照）

### 2.1 采样协议（与工作一 `SC@5` 100% 相同）
- **测试集**：`MBPP+` 全部 **338 道 Held-Out 测试题**（`get_mbpp_plus()[40:]`）。
- **底座与参数**：`qwen-flash`、`T = 1.0`、`max_tokens = 1000`、`enable_thinking = False`、**无 system prompt、无角色设定**。
- **提示词**：单条 user 消息 `f"{rec['prompt']}\n\nLet's think step by step."`，每题独立采样 **`K = 5` 次**。
- **全量留痕**：将每题的全部 5 份原始文本回复永久保存至 `results/exp39_true_blind_sc5/raw_5samples.jsonl`，以便在**同一批随机采样**上 0 API 精确对照两种聚合方式。

### 2.2 两种聚合方式（严格控制唯一变量：是否使用 `entry_point`）

| 聚合方式 | 代码提取 | 合法性过滤 | 多数投票规则 |
| :--- | :--- | :--- | :--- |
| **A. 真理盲测版 `SC@5`（无 `entry_point`）** | 通用正则取最后一个代码块 + `prepend_prompt_imports`（与多智能体 100% 同款） | 仅做纯 Python 语法检查（`ast.parse` 可解析，**不看 `entry_point`**） | 规范化 `ast.unparse` 直接 `Counter.most_common(1)` 纯多数投票 |
| **B. 旧版 `SC@5`（带 `entry_point` 滤网）** | 用 `rec["entry_point"]` 筛选代码块 | `ast.parse` + 强制 `node.name == entry_point` 过滤 | 过滤后再做 `ast.unparse` 多数投票 |

### 2.3 评测指标
- 将 A、B 两套聚合生成的 338 题 `samples.jsonl` 分别送入官方 `evalplus.evaluate`（与 `EXP-33/34/36` 100% 同评测机），严格统计：
  - **Base Pass@1** 与 **Strict Plus Pass@1**；
  - **精确净差 $\Delta = \text{Plus}(\text{旧版}) - \text{Plus}(\text{真理盲测版})$**，并逐题列出靠 `entry_point` 滤网“作弊救活”的具体题号与票型分布。

---

## 3. 费用、耗时与工程隔离保障

- **API 调用数**：`338 题 × 5 次 = 1,690 次` `qwen-flash` 调用（预计 `~1.14M` tokens）。
- **预计费用**：约 **¥1.3 元人民币**。
- **预计耗时**：生成约 5–6 分钟 + 两轮本地官方 `EvalPlus` 评测约 4–5 分钟（总计 ~10 分钟）。
- **零覆盖与断点续跑**：
  - 独立脚本：`experiment/run_exp39_true_blind_sc5.py`
  - 独立目录：`results/exp39_true_blind_sc5/`（绝不修改 `EXP-34` 或 `GDesigner` 任何已有文件）
  - 每完成 20 题立刻落盘 `raw_5samples.jsonl` 与累计 Token 统计并打印进度，支持任意中断续跑。
- **预期产出**：实验完成后输出 `docs/experiments/EXP_39_TRUE_BLIND_SC5_MBPP_REPORT.md`，给出真理盲测 `SC@5` 的确切分数以及与工作二 `EXP-36` (`72.19%`) 的 100% 公平对决结论。
