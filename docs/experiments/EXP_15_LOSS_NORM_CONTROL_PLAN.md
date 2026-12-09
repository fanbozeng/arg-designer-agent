# EXP-15 执行方案（v1.1 修订版）：`weight_sum` vs `batch_size` 损失归一化 0-API 本地机制对照

> **适用分支**：`exp/dag-dpo-v2-pref-aug`（基于 `HEAD 6158364` 及工作区现有 `experiment/train_dag_dpo.py`）  
> **预计耗时**：本地 CPU 约 8–12 分钟  
> **云端 API 费用**：**0 次调用 / ¥0.00（硬红线：全程禁止任何云端 LLM API 请求）**

---

## 1. 实验目标与核心假设

在 [experiment/train_dag_dpo.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/train_dag_dpo.py) 中，原损失按当前 batch 权重和归一化：
$$\mathcal{L}_{\text{DPO}} = \frac{\sum_{i \in \mathcal{B}} w_i \ell_i}{\sum_{i \in \mathcal{B}} w_i}$$
当一个 mini-batch **全部由 `Pass/Pass` 节俭辅轨样本（$w_i \in [0.02, 0.10]$）组成**时，分子分母的统一缩放因子会相互抵消，导致辅轨低权重在纯辅轨 batch 中被约掉；而改为 `loss_normalization="batch_size"`（分母固定为 $|\mathcal{B}|$）后，低权重会保留在损失尺度中。

本实验通过严格配对、完全可复现的本地对照，分层回答三个具体问题：
1. **损失/梯度机制**：在纯辅轨 batch 中，`batch_size` 相对 `weight_sum` 是否按预期压低了损失尺度与总更新梯度范数？
2. **节点行为变化**：两种口径在 `AQuA`、`MBPP+`、`HumanEval+` 上跨 3 个随机种子是否稳定改变了采样节点分布与 `STOP@2` 比例？
3. **验证偏好指标**：在 6 题验证集上，主轨排序率（`val_main_acc`）、总排序率（`val_pair_acc`）与 `val_chosen_delta` 是否呈现同向变化？

---

## 2. 严格配对控制变量（唯一自变量 = `loss_normalization`）

### 固定不变与显式配对条件
* **评测域与输入缓存**（纯本地读取，不触发冷启动）：
  * `results/pilot_dag_dpo_mbpp_plus/cold_start_pool.pt`（`MBPP+`）
  * `results/pilot_dag_dpo_aqua/cold_start_pool.pt`（`AQuA`）
  * `results/pilot_dag_dpo_humaneval_plus/cold_start_pool.pt`（`HumanEval+`）
  * 所有候选图均按 `nodes >= 2` 过滤。
* **训练 / 验证切分**：
  * 每个域按 `task_id` 固定做 **80% 训练 / 20% 验证**（24 题训练 / 6 题验证，`split_seed=42`）。
* **显式配对 SFT Checkpoint（杜绝依赖隐式随机状态“碰巧一致”）**：
  * 对每个 `(benchmark, seed)`（`seeds = [42, 43, 44]`）：
    1. 先执行 **1 次 SFT 预热**（`sft_epochs=25, lr_sft=1e-3, seed=seed`），显式保存 `sft_state_dict = copy.deepcopy(model.state_dict())`（可同时落盘至 `results/exp15_loss_norm/sft_ckpts/{benchmark}_seed{seed}.pt`）；
    2. Group A 与 Group B **均从这份完全相同的 `sft_state_dict` 加载权重，并设 `sft_epochs=0` 直接分叉进入 DPO**，且两者在分叉瞬间使用完全一致的冻结参考模型 `ref_model`（即同一份 `sft_state_dict`）。
* **显式固定可复现的 Batch 序列**：
  * 对每个 `(benchmark, seed)`，在进入 DPO 前预先生成一次确定性的 `fixed_batches_by_epoch[ep]`（覆盖全部 `dpo_epochs=10` 轮，`batch_size=8`），通过 `pair_batch_sampler` 让 Group A 与 Group B **按完全相同的 epoch 和 batch 顺序**消费同一份列表。
* **固定训练超参**：
  * `use_struct_dec=True`, `struct_d_model=64`, `min_nodes=2`
  * `lexicographic=True`, `w_main=1.0`, `w_aux=0.1`, `dag_aug_perms=3`（启用现有 `1/K` 权重归一化）
  * `dpo_epochs=10`, `lr_dpo=5e-5`, `beta=0.15`, `lam_pop=0.5`, `alpha_mle=0.1`, `alpha_dpo=1.0`, `batch_size=8`

### 唯一自变量（2 组对照）
1. **Group A（基线）**：`loss_normalization="weight_sum"`
2. **Group B（实验）**：`loss_normalization="batch_size"`

---

## 3. 执行脚本要求与严谨指标定义

新建本地脚本 `experiment/run_exp15_loss_norm_control.py`（复用现有 `train_dag_dpo` 的 `loss_normalization`、`pair_batch_sampler` 与 `on_batch_complete` 回调），记录以下 4 类指标：

1. **Batch 构成与损失/总梯度机制指标**（通过 `on_batch_complete(ep, step, batch, metrics, grad_norm)` 收集）：
   * 对每个 DPO batch 显式记录：`n_main`（`correctness` 数）、`n_aux`（`parsimony` 数）、`dpo_weight_sum`、`mle_weight_sum`、`dpo_loss`、`mle_loss`、`total_loss`、以及 **`total_grad_norm_before_clip`**（明确标注为 **DPO 与 MLE 合并后、梯度裁剪前的总梯度范数**，不误标为纯辅轨 DPO 梯度）；
   * 按 batch 构成拆分为三类：`pure_main`（`n_aux == 0`）、`mixed`（`n_main > 0 and n_aux > 0`）、`pure_aux`（`n_main == 0`），分别汇总各组数量、平均权重和、平均 `dpo_loss`、平均 `mle_loss` 与平均 `total_grad_norm_before_clip`（`mean ± std`）。
2. **验证集对齐指标**（在 `dpo_epochs` 的第 `2, 5, 10` 轮及终点记录）：
   * `val_main_acc`（`Pass/Fail` 主轨排序准确率）
   * `val_pair_acc`（全部偏好对排序准确率）
   * `val_chosen_delta`（正样本相对参考模型的对数概率变化）
   * `val_loss`
3. **离线采样拓扑与 `STOP@2` 定义**（0 API，调用本地 `model.sample()`）：
   * 训练结束后，对每域的 6 道验证题各采样 **15 次**（每种子共 90 次采样）；
   * **`STOP@2` 明确定义**：直接读取 `model.sample()` 记录的 `third_node_decision`，定义为 **“到达第 3 个节点决策的采样中，做出 `STOP` 决策的次数 / 到达第 3 个节点决策的总采样次数”**；
   * 与 **`2 / 3 / 4 / 5` 节点分布占比**、平均节点数（`mean ± seed_std`）并列报告。
4. **结果落盘**：
   * 原始统计 JSON：`results/exp15_loss_norm/summary.json`
   * 简明实验报告：`docs/experiments/EXP_15_LOSS_NORM_CONTROL_REPORT.md`

---

## 4. 三层分维度判读框架（不自动修改默认实现）

由于单域验证集仅含 6 道题，本实验**不设“自动改默认实现”的硬切换开关**，而是按以下三层分别给出实证结论，供人工决策下一步：

1. **第一层（机制层）**：在 `pure_aux` batch 中，`batch_size` 是否确实拉低了 `dpo_loss`、`mle_loss` 与合并后 `total_grad_norm_before_clip`？纯辅轨 batch 实际占比是多少？
2. **第二层（拓扑行为层）**：跨 3 个随机种子，两种归一化口径是否稳定改变了 `STOP@2` 比例、平均节点数或跨种子节点标准差？
3. **第三层（验证偏好层）**：在 6 题验证集上，`val_main_acc`、`val_pair_acc`、`val_chosen_delta` 是否与前两层呈同向改善？

> **结论口径规范**：
> * 若三层结果一致同向改善，则在报告中建议将 `batch_size` 纳入候选默认配置，再进入后续付费复测评估；
> * 若结果混杂或无明显差异，则**保留当前默认实现不变**，如实记录“在当前 3 域、固定 batch=8 与给定超参设置下未观测到稳定增益”（不将其泛化为对其他批次策略或任务无效）。

---

## 5. 执行纪律（给执行者的硬约束）

1. **禁止调用任何云端 API**：脚本不得调用任何在线 LLM 推理接口（仅本地 PyTorch + 本地缓存 `cold_start_pool.pt` + 本地 `all-MiniLM-L6-v2`）。
2. **禁止改动 `main` 分支及外部仓库**：所有改动严格留在 `exp/dag-dpo-v2-pref-aug`。
3. **先跑单测再跑实验**：运行 `experiment/run_exp15_loss_norm_control.py` 前，先确认 `tests/test_dag_dpo_arg.py` 全部通过。
4. **跑完后暂停汇报**：产出 `summary.json` 和 `EXP_15_LOSS_NORM_CONTROL_REPORT.md` 后即停，**不自动修改默认参数，不启动任何付费 API 评测**。
