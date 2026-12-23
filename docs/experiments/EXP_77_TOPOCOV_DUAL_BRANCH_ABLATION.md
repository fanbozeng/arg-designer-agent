# EXP-77 实验对齐文档：`TopoCov` 内部双支路控制变量拆解（`w/o BiDAG-Attn` vs. `w/o OrthoProj`）

> **目的**：回应审稿人核心质疑——论文标题与方法主打“正交信息增益”，但表 4 仅对 `TopoCov`（Module 1）做了整体消融（退回 1D GRU）。本实验在跌幅最大的两个代表性推理域上，将 `TopoCov` 内部精确拆解为 **双向有向前沿注意力支路（`BiDAG-Attn` / `FDAGNNEncoder`）** 与 **正交子空间覆盖残差支路（`OrthoProj` / `OrthoCovModule`）**，坐实两个子模块的独立贡献与协同互补关系。

---

## 1. 分支与代码版本
- **Git 分支**：`exp/dag-dpo-v2-pref-aug`（工作二 `arg-designer-agent` 仓库，绝不触碰 `main`）
- **核心改动**：
  - 在 `experiment/model.py` 的 `_aggregate_prefix_struct()` 中增加向后兼容消融开关 `args.struct_ablation`（默认 `None`，不影响任何既有实验）：
    - **`w/o BiDAG-Attn`**（`struct_ablation="wo_bidag"`）：置零双向图注意力输出 `[g_bar, f_bar]`，仅保留正交残差支路 `[r_rem, delta_t]`（保持 `struct_out_proj` 输入维度 `3*d_struct+1` 与参数初始化尺度完全一致）。
    - **`w/o OrthoProj`**（`struct_ablation="wo_ortho"`）：置零正交子空间残差输出 `[r_rem, delta_t]`，仅保留双向有向图前沿注意力支路 `[g_bar, f_bar]`。
  - 新增统一运行脚本 `experiment/run_exp77_topocov_dual_branch.py`（支持断点续跑与独立 Token 统计）。

---

## 2. 数据集与切分口径（100% 对齐表 4 既有消融）
选取表 4 中 `w/o TopoCov` 跌幅最大的两个代表性推理域：

| 数据集 | 偏好池来源（0 训练 API） | 角色池口径 | Cold-Start 训练集 | Held-Out 测试集 | 已有 `Full` vs. `w/o TopoCov` 参照 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`MMLU-Pro`** | `results/exp18_mmlu_pro/enriched_pool.pt` | `exp18_mmlu_pro` 原生角色池 | 30 题 | **160 题** | `76.88%` → `73.12%` (**`-3.76%`**) |
| **`AQuA-RAT`** | `results/exp38_aqua_clean_roles/enriched_pool.pt` | `CLEAN_MATH_ROLES`（对齐 `exp40`） | 30 题 | **214 题** | `90.19%` → `86.92%` (**`-3.27%`**) |

- **总评测规模**：2 个变体 × (160 + 214) = **748 题**（4 组运行，可与 `EXP-76A` 并行执行）。

---

## 3. 模型与 API 配置
- **LLM 底座**：`qwen-flash`
- **接口地址**：`https://dashscope.aliyuncs.com/compatible-mode/v1`（沿用 `.env`）
- **推理参数**：`temperature = 1.0`, `max_tokens = 1000`, `ENABLE_THINKING = false`, `seed = 42`
- **训练超参**：完全复用表 4 统一配置（`sft_epochs=25`, `dpo_epochs=15`, `lr=1e-4`, `beta=0.15`, `lam_pop=0.05`, `no_repeat_roles=True`, `seed=42`，纯 CPU 训练每组约 15 秒、0 API 消耗）

---

## 4. 评测指标与产物保存路径（不入库）
- **核心指标**：Exact Choice Accuracy、Eval 总 Token、API 调用次数、平均节点数、重复角色题数（`0/N`）
- **预期耗时与成本**：4 组并发跑预计约 **18–25 分钟**，总计约 **`~4.5M–5.5M` Token**
- **产物路径**：
  - 结果：`results/exp77_topocov_dual_branch/{mmlu_pro,aqua}_{wo_bidag,wo_ortho}/{per_task.json,summary.json}`
  - 汇总：`results/exp77_topocov_dual_branch/summary.json`
  - 日志：`logs/exp77/exp77_dual_branch.log`

---

## 5. 实验验证假设与论文落位
- **验证假设**：`Full (BiDAG-Attn + OrthoProj)` > `w/o BiDAG-Attn` & `w/o OrthoProj` > `w/o TopoCov (1D GRU)`，证明两条支路各自独立有效且不可相互替代——其中 `OrthoProj` 显式提供未覆盖语义残差驱动正交补人/停机，`BiDAG-Attn` 感知有向拓扑前沿信息流。
- **论文落位**：直接作为表 4 的子表（表 4b：`TopoCov` 内部双支路细粒度拆解）写入工作二第 4.3 节及大论文第 4 章。
