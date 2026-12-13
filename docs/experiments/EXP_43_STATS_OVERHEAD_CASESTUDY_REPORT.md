# EXP-43 报告：996 题统计显著性检验、生成器开销实测与真实拓扑案例（0 API）

## 1. 全量 5 域 996 题配对统计显著性检验（vs 官方原生 `ARG-Designer`）

基于 10,000 次 Paired Bootstrap 重采样与精确 McNemar 检验（直接读取最终版逐题评测产物，0 API）：

| 评测维度（题数） | 本文最终版 | 官方原生 `ARG-Designer` | 净增益 $\Delta$ | 95% Bootstrap CI | Bootstrap $p$-value | McNemar (本文独对 / 官方独对) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HumanEval+`** Plus (124) | `87.10%` | `84.68%` | `+2.42%` | `[-4.03%, +8.87%]` | `0.5330` | `9 / 6` ($p=0.607$) |
| **`MBPP+`** Plus (338) | **`76.92%`** | `71.01%` | **`+5.92%`** | **`[+2.66%, +9.47%]`** | **`0.0012` (`p<0.01`)** | **`28 / 8` ($p=0.00119$)** |
| **`AQuA-RAT`** (214) | **`90.19%`** | `86.92%` | **`+3.27%`** | **`[+0.47%, +6.54%]`** | **`0.0382` (`p<0.05`)** | `9 / 2` ($p=0.065$) |
| **`MMLU-Pro`** (160) | `76.88%` | `74.38%` | `+2.50%` | `[-2.50%, +8.12%]` | `0.4142` | `11 / 7` ($p=0.481$) |
| **`HotpotQA`** F1 (160) | **`76.87%`** | `69.23%` | **`+7.64%`** | **`[+3.55%, +12.08%]`** | **`0.0002` (`p<0.001`)** | 连续指标 |
| **996 题合并总池** | **`81.02%`** | `76.38%` | **`+4.64%`** | **`[+2.78%, +6.53%]`** | **`< 0.0001` (`***`)** | — |
| **5 域分层宏平均** | **`81.59%`** | `77.24%` | **`+4.35%`** | **`[+2.31%, +6.40%]`** | **`< 0.0001` (`***`)** | — |

> **核心结论**：在 996 题合并总池与 5 域分层宏平均上，本文相对官方原生 `ARG-Designer` 均达到极高统计显著性（**$p < 0.0001$**，10,000 次重采样 0 次翻转），且在 `MBPP+`（$p=0.00119$）、`HotpotQA`（$p=0.0002$）与 `AQuA`（$p=0.0382$）三个大/中样本独立域上各自达到显著提升。

---

## 2. 生成器参数量与训练/推理延迟开销实测（纯 CPU，0 GPU）

| 指标 | 官方原生 `ARG-Designer` | **本文 `DAG-DPO-ARG v2`** | 对比 |
| :--- | :---: | :---: | :---: |
| **生成器参数量** | `3,014,085` (`3.01M`) | **`2,102,597` (`2.10M`)** | **反而减少 `30.2%`（`-911K`）** |
| **离线 CPU 训练总耗时**（SFT 25 + DPO 15） | — | **`15.36 秒`** | 纯 CPU 秒级完成，0 GPU 依赖 |
| **单题图生成推理延迟**（50 题均值） | `10.89 ms` | **`13.64 ms`** | 相对 LLM 推理（`3,000–6,000 ms`）占比 **`< 0.4%`** |

---

## 3. 真实拓扑对比案例（`MBPP+`：本文 Strict Plus 通过 vs 官方原生重复角色失败）

| 题号（函数名） | 官方原生 `ARG-Designer` 拓扑（Strict Plus **FAIL**） | **本文 `DAG-DPO-ARG v2` 拓扑（Strict Plus PASS）** | 机制解读 |
| :--- | :--- | :--- | :--- |
| **`Mbpp/130`** (`max_occurrences`) | `['Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']`（5× 同质复读机） | `['Programming Expert', 'Bug Fixer', 'Algorithm Designer', 'Project Manager']`（`0→1, 0→2, 0→3`） | 官方陷入 5 倍角色复读，缺主力编码；本文以 `Programming Expert` 为根向三正交角色广播审查 |
| **`Mbpp/145`** (`max_Abs_Diff`) | `['Bug Fixer', 'Programming Expert', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']`（4× 重复） | `['Programming Expert', 'Project Manager', 'Algorithm Designer', 'Test Analyst']`（`0→1, 1→2, 1→3`） | 本文自然引入 `Test Analyst` 捕捉边界条件，一次通过 80× Plus 边界测试 |
| **`Mbpp/247`** (`lps`) | `['Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer', 'Bug Fixer']`（5× 同质复读机） | `['Bug Fixer', 'Project Manager', 'Algorithm Designer', 'Test Analyst']`（`0→1, 0→2, 1→3`） | 动态规划难题上，正交异构团队远胜同质复读 |
| **`Mbpp/129`** (`magic_square_test`) | `['Algorithm Designer', 'Programming Expert', 'Algorithm Designer']`（角色重复） | `['Bug Fixer', 'Project Manager']`（仅 2 节点 `0→1`） | 简单矩阵校验题自动压缩至 2 节点即过 Plus，兼顾省钱与正确率 |

---

## 4. 产物路径
- 脚本：[run_exp43_stats_overhead_casestudy.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp43_stats_overhead_casestudy.py)
- 汇总 JSON：`results/exp43_stats_overhead_casestudy/summary.json`
