# EXP-36 实验方案：干净 5 角色池 + 训练集 EvalPlus Plus 对齐偏好池（`HumanEval+` 30 题验证）

## 1. 问题背景与第一性原理根因

在 `EXP-33` 与 `EXP-35` 官方严格 `EvalPlus Plus`（Base + 80× 边界用例）同口径对决中，我们发现：
- `MBPP+` (338)：`EXP-18` **`71.89%`**（2.04 节点）与官方原生 `ARG-Designer` `71.89%`（3.55 节点）持平，超工作一 `GDesigner`（`70.12%`）。
- `HumanEval+` (124)：`EXP-18` **`81.45%`**（101/124，2.00 节点）落后官方原生 `ARG-Designer` **`84.68%`**（105/124，3.48 节点）4 题（`-3.23%`）。

通过对 `EXP-18` 与官方原生在错题代码、采样角色组合及 `enriched_pool.pt` 训练池的逐题解剖，我们定位出 **3 条最底层的第一性原理根因**：

1. **训练信号坍塌（97% 虚假满分）**：`EXP-18` 的 30 道 `HumanEval+` 训练题此前仅用 3 条 Base 玩具用例打分，导致 231 个候选图中高达 **224 个（`97.0%`）全是 `score = 1.0`**（2 节点通过率 `97.1%`，3 节点 `96.7%`，甚至含 `Stupid Programmer` 的图也有 25 个满分）。正确率信号完全失效后，Cost-Aware Graph-DPO 只能纯按 Token 惩罚把 3 节点完整流水线当负样本打压，强行将 100% 题目压扁到 2 节点。
2. **2 节点结构残缺（瘸腿团队）**：实测 `EXP-18` 在 `HumanEval+` 85% 的测试题（34/40）都采样出了 **`('Test Analyst', 'Bug Fixer')`**——**没有 `Algorithm Designer` 也没有 `Programming Expert`**（只有测试员和修补丁的，没有写算法的主力）；在 `MBPP+` 90% 的测试题（36/40）只选 `PM + Algo / Prog + PM`——**完全没有测试员和修 Bug 角色**。
3. **代码角色池被污染（7 角色 vs 官方 5 角色）**：官方原生 `ARG-Designer` 只用 5 个干净角色，而我们此前错误加载了 7 个角色，把 **`Stupid Programmer`** 和 **`Normal Programmer`** 混入了代码训练池与推理空间。

---

## 2. 实验设计（治本方案，0 魔改、0 数据泄漏）

### 2.1 严格数据划分（与 `EXP-18` 100% 一致）
- **训练集**：严格锁定前 **30 题**（`get_human_eval_plus()[0:30]`），与 `EXP-18` 5 域训练规模完全一致。
- **测试集**：严格隔离 held-out **124 题**（`get_human_eval_plus()[40:]`），**训练期 0 接触测试集**。

### 2.2 两项核心治本改进
1. **清理污染角色池（对齐官方 5 个干净代码角色）**：
   - 仅保留：`Project Manager`, `Algorithm Designer`, `Programming Expert`, `Test Analyst`, `Bug Fixer`；
   - 彻底剔除：`Stupid Programmer`, `Normal Programmer`。
2. **训练-测试验证器对齐（30 道训练题用官方 `EvalPlus Plus` 严格打分）**：
   - 为每道训练题（30 题）生成 **6 个正交无重复角色候选图**（覆盖 2 节点精简链 + 3 节点完整互补链，如 `Algorithm Designer → Programming Expert → Test Analyst/Bug Fixer`、`Project Manager → Programming Expert → Bug Fixer`、`Algorithm Designer → Bug Fixer` 等）；
   - 将这 `30 × 6 = 180` 个训练候选图生成的 Python 代码，**直接送入官方 `evalplus.evaluate`（仅评估 `[0:30]` 训练集！）** 按 Strict Plus（`base_status == "pass" and plus_status == "pass"`）打 `0/1` 真实边界分；
   - **预期机制**：80× 边界用例会直接击穿瘸腿 2 节点的虚假满分，让真正具备边界防御力的 2/3 节点正交协作链胜出，DPO 从而真正学会按题难度自适应分配 2–3 节点正交专家。

### 2.3 模型与超参数（100% 沿用 `EXP-18` 统一超参，不调参）
- **模型架构**：`ARGDesigner` + M1 `StructDec` (`use_struct_dec=True`) + M3b `no_repeat_roles=True`
- **训练超参**：`sft_epochs=25`, `dpo_epochs=15`, `lr=1e-4`, `beta=0.15`, `lam_pop=0.05`, `node_loss_alpha=0.5`, `seed=42`
- **底座推理**：`qwen-flash`, `T=1.0`, `ENABLE_THINKING=false`, `max_tokens=1000`, `num_rounds=2`
- **最终评测**：held-out 124 题生成全量 `samples.jsonl`，送官方 `evalplus.evaluate` 统一输出 **Base Pass@1** 与 **Strict Plus Pass@1**。

---

## 3. 成功标准与后续路线

| 指标 | 当前 `EXP-18` (Base 训练) | 官方原生 `ARG-Designer` | 工作一 `GDesigner` | **`EXP-36` 目标** |
| :--- | :---: | :---: | :---: | :---: |
| `HumanEval+` Strict Plus (124) | `81.45%` (101/124) | `84.68%` (105/124) | `85.48%` (106/124) | **`≥ 85.48%`（反超官方，冲击 #1）** |
| 平均节点数 | `2.00` | `3.48` | `5.00` | **`2.2–3.0`（显著省于官方）** |
| 重复角色题数 | `0 / 124` | 存在 | — | **`0 / 124`** |

- 若 `HumanEval+` 验证成功反超官方原生 `ARG-Designer`，再按完全相同的 30 题方案推广至 `MBPP+`（338 题）。

---

## 4. 费用、耗时与工程隔离保障

- **API 调用数**：
  - 30 训练题 × 6 候选图（平均 ~2.5 节点 × 2 轮 + 1 决策 ≈ 6 次/图）≈ `1,080` 次
  - 124 测试题 × ~6 次/题 ≈ `744` 次
  - **合计**：约 **`1,820` 次** `qwen-flash` 调用（约 `1.2M` tokens）
- **预计费用**：约 **¥1.3–1.6 元人民币**
- **预计耗时**：约 **5–7 分钟**
- **零覆盖与断点续跑**：
  - 独立脚本：`experiment/run_exp36_code_plus_aligned.py`
  - 独立目录：`results/exp36_code_plus_aligned/`（绝不触碰 `exp18_*` / `exp33_*` 任何文件）
  - 训练池构建（每 5 题）与测试推理（每 20 题）均支持断点续跑与实时进度打印。
