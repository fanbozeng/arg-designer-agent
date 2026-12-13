# EXP-41 实验报告：修复 `MBPP+` 内置 `assert ` 单测提取 Bug 后的严格 `EvalPlus Plus` 对比

## 1. 排雷背景与 2 行修复

经源码自查确认，工作二（`arg-designer-agent`）的 `mas_framework/agents/code_writing.py` 与 `mas_framework/agents/final_decision.py` 存在与工作一（`GDesigner`）完全相同的底层 Bug：
- 原版 `extract_example()` 仅解析 HumanEval 风格的 `>>>` doctest 行，而 `MBPP+` 全部 **378 / 378** 道题均以 `assert ` 书写公开示例断言；
- 导致 `self.internal_tests` 在 `MBPP+` 上永远为 `[]`，`PyExecutor().execute(output, [])` 恒返回 `is_solved = True`，既放过了错误函数名与逻辑 Bug，又令单测通过即短路机制 100% 瘫痪。

在两处 `extract_example()` 中补齐与工作一完全一致的 2 行解析（`elif line.startswith('assert '): results.append(line)`）后，单元测试确认 `MBPP+` 提取率从 **`0 / 378`** 恢复至 **`378 / 378`（100%）**，`HumanEval+` 保持 `77 / 164` 零回归。

---

## 2. 0 训练 API 同权重重测结果（`MBPP+` 338 题 Held-Out）

直接加载已有权重（0 训练 API），统一官方 `evalplus.evaluate`（Base + 80× Plus 边界用例）严格评测，并记录零竞态的整组真实 Token 与 API 调用数：

| 方法（`MBPP+` 338 题，均修复 `assert ` + 官方 Strict `EvalPlus Plus`） | Base Pass@1 | **Strict Plus Pass@1** | **总 Token** | **API 次数** | 平均节点 | 重复角色 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 修复前 `EXP-36`（`internal_tests=[]` Bug） | `86.69%` (293/338) | `72.19%` (244/338) | — | — | `3.35` | `0 / 338` |
| 官方原生 `ARG-Designer`（修复后） | `86.39%` (292/338) | `71.01%` (240/338) | `0.89M` (889,976) | `1,865` | `3.47` | `228 / 338` |
| 工作一 `GDesigner`（修复后） | `91.42%` (309/338) | `73.96%` (250/338) | `0.79M` | `1,442` | `5.00` | — |
| 工作一 `G-Designer`（修复后） | — | `74.85%` (253/338) | `1.35M` | — | `5.00` | — |
| 旧版特权 `SC@5` / 真理盲测 `SC@5` | `89.35%` / `80.77%` | `73.96%` / `67.46%` | `1.14M` | `1,690` | `1.00×5` | — |
| **本文 `EXP-36`（修复后，`EXP-41`）** | **`91.42%` (309/338)** | **`76.92%` (260/338, 断层 #1!)** | **`0.67M` (669,387, 最低!)** | **`1,227` (最少!)** | **`3.45`** | **`0 / 338`** |

---

## 3. 核心洞察：为什么修完 `assert ` 后我们暴涨 `+4.73%`，而官方原生反而停在 `71.01%`？

1. **精度断层登顶**：本文 `EXP-36` 在修复后 Strict Plus 从 `72.19%` 飙升至 **`76.92%`（`+4.73%`）**，领先同修复版官方原生 `ARG-Designer` **`+5.91%`**，领先修复版工作一 `GDesigner` **`+2.96%`**，领先修复版 `G-Designer` **`+2.07%`**，甚至正面超越旧版特权 `SC@5` **`+2.96%`**（超越真理盲测 `SC@5` **`+9.46%`**）！
2. **成本全场最低**：仅消耗 **`0.67M` Token / `1,227` 次 API**，较官方原生（`0.89M` / `1,865` 次）节省 **`24.8%` Token / `34.2%` API**，较修复版工作一 `GDesigner`（`0.79M` / `1,442` 次）再省 **`15.3%` Token / `14.9%` API**，较修复版 `G-Designer`（`1.35M`）腰斩 **`50.4%`**！
3. **底层机制归因**：官方原生 `ARG-Designer` 在 `MBPP+` 上高达 **`228 / 338` 题（67.5%）存在角色重复**（如 `5× Bug Fixer` 复读机），缺少 `Programming Expert` 首轮输出干净可执行代码，导致内置单测短路难以触发（API 仍高达 `1,865` 次）；而本文 `0 / 338` 正交无重复拓扑首轮即由主力编码专家产出规范代码，配合单测即时验证与短路，实现了精度与省钱的双重爆发。

---

## 4. 产物路径
- 修复文件：[code_writing.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/mas_framework/agents/code_writing.py)、[final_decision.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/mas_framework/agents/final_decision.py)
- 评测脚本：[run_exp41_mbpp_assert_fix.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_exp41_mbpp_assert_fix.py)
- 结果产物：`results/exp41_mbpp_assert_fix/{summary.json, exp36_mbpp_fixed/, official_native_mbpp_fixed/}`
