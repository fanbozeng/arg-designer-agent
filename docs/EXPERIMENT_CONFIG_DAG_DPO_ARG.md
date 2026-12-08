# 实验配置文件：`DAG-DPO-ARG` 全量 5 域主实验与 4 行消融方案

> **适用分支**：`exp/prefix-mu-arg`（最新提交 `abc8a53`）  
> **运行脚本**：[experiment/run_pilot_dag_dpo_general.py](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/experiment/run_pilot_dag_dpo_general.py)  
> **目标**：严格对齐官方 `ARG-Designer`（`EXP-01`）与你第一篇工作的 5 域 996 题基准，产出可直接写入论文的主实验表、4 行消融表与帕累托权衡曲线。

---

## 1. 统一实验配置（YAML 规范）

```yaml
experiment:
  name: "DAG-DPO-ARG-5Domain-Full"
  branch: "exp/prefix-mu-arg"
  seed: 42

llm_backend:
  model: "qwen-flash"
  temperature: 1.0
  enable_thinking: false
  max_tokens: 1000            # 与 EXP-01 官方 ARG-Designer 严格一致
  num_rounds: 2               # 与 EXP-01 严格一致
  batch_size: 4               # 并发批次大小

benchmarks:                   # 5 域共 996 道 Held-Out 测试题（前 40 题留作训练池，绝不泄漏）
  - name: "hotpotqa"          # 30 train / 160 test | 主指标: F1 (附 EM) | 已缓存冷启动池
    n_train: 30
    n_eval: 160
  - name: "mmlu_pro"          # 30 train / 160 test | 主指标: Acc
    n_train: 30
    n_eval: 160
  - name: "aqua"              # 30 train / 214 test | 主指标: Acc
    n_train: 30
    n_eval: 214
  - name: "humaneval_plus"    # 30 train / 124 test | 主指标: Pass@1
    n_train: 30
    n_eval: 124
  - name: "mbpp_plus"         # 30 train / 338 test | 主指标: Pass@1 | 已缓存冷启动池
    n_train: 30
    n_eval: 338

cold_start:
  candidate_topologies:       # 覆盖精简/中等/冗余三档，同时保留正样本与失败/臃肿负样本
    - ["Chain", 2]
    - ["Chain", 3]
    - ["Star", 4]
  min_nodes: 2                # 与官方 ARG-Designer 一致，强制多智能体协作图
  max_nodes: 5

model_module1_struct_dec:     # 模块 1：F-DAGNN + OrthoCov 残差结构感知前缀图解码器
  use_struct_dec: true
  struct_d_model: 64
  num_gnn_layers: 1
  orthocov_eta: 1.0e-3
  dropout: 0.2
  residual_init_std: 0.01     # 均值锚点残差初始化，防止小样本过拟合

training_module2_graph_dpo:   # 模块 2：代价感知保守偏好优化（Cost-Aware cDPO）
  use_graph_dpo: true
  lam: 0.05                   # 默认均衡预算权重 U_lam = Score - lam * Tokens / C_ref
  min_margin: 0.015           # 构造偏好对的最小效用差
  max_pairs_per_task: 6
  sft_epochs: 30
  lr_sft: 1.0e-3
  dpo_epochs: 15
  lr_dpo: 1.0e-4
  dpo_weight_decay: 1.0e-2
  beta: 0.15
  alpha_dpo: 1.0
  label_smoothing_eps: 0.05   # 保守 cDPO 平滑，防小样本 margin 爆炸
  batch_size: 8

ablation_variants:            # 对标 GoAgent Table 2 的标准 4 行消融
  - id: "full"
    label: "DAG-DPO-ARG (Full)"
    use_struct_dec: true
    use_graph_dpo: true
  - id: "wo_m1"
    label: "w/o StructDec (1D GRU + Graph-DPO)"
    use_struct_dec: false
    use_graph_dpo: true
  - id: "wo_m2"
    label: "w/o Graph-DPO (StructDec + Pos-Only MLE)"
    use_struct_dec: true
    use_graph_dpo: false
  - id: "wo_all"
    label: "w/o ALL (Official ARG-Designer, EXP-01)"
    use_struct_dec: false
    use_graph_dpo: false
    reuse_exp01: true         # 直接复用 results/5domain_baseline/，0 API 费用
```

---

## 2. 精确 API 调用量与人民币费用预算（`qwen-flash` 实测单价）

> 按阿里云百炼 `qwen-flash` 公开单价（输入 `¥0.15 / 1M`，输出 `¥1.50 / 1M`）与 `EXP-01` 各域真实平均 token 测算；`MBPP+` 与 `HotpotQA` 的 30 题冷启动池已在 Pilot 阶段缓存，**0 重复费用**。

| 数据集 | 全量测试题数 | 需补冷启动 API / 费用 | `Full (M1+M2)` 评测 API / 费用 | 2 组消融 (`w/o M1`, `w/o M2`) API / 费用 | 单域全量 4 行合计 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`HotpotQA`** | `160` | `0`（已缓存）/ `¥0.00` | `816` / `¥0.60` | `1,632` / `¥1.20` | **`¥1.80`** |
| **`MMLU-Pro`** | `160` | `630` / `¥0.77` | `816` / `¥1.00` | `1,632` / `¥1.99` | **`¥3.76`** |
| **`AQuA`** | `214` | `630` / `¥0.60` | `1,091` / `¥1.05` | `2,182` / `¥2.09` | **`¥3.74`** |
| **`HumanEval+`** | `124` | `630` / `¥0.22` | `632` / `¥0.22` | `1,264` / `¥0.45` | **`¥0.89`** |
| **`MBPP+`** | `338` | `0`（已缓存）/ `¥0.00` | `1,724` / `¥0.39` | `3,448` / `¥0.78` | **`¥1.17`** |
| **5 域 996 题总计** | **`996`** | **`1,890` / `¥1.59`** | **`5,079` / `¥3.27`** | **`10,158` / `¥6.51`** | **`¥11.38`** |

* **仅跑主表（补 3 域冷启动 + 5 域 996 题 `Full`）**：约 `6,969` 次 API，**约 ¥4.86 元**；
* **跑齐完整 5 域 996 题 4 行消融表**：约 `17,127` 次 API，**约 ¥11.38 元**（`w/o ALL` 官方 `ARG-Designer` 直接复用 `EXP-01`，0 费用）。

---

## 3. 论文主实验与消融表结构（预期交付物）

### 表 1：5 域 996 题主实验对比表（同底座 `qwen-flash`、`T=1.0`、`max_tokens=1000`）
* **已有基线直接复用（0 费用）**：
  * `GPTSwarm` (`73.30%`) / `AgentPrune` (`73.58%`) / `ARG-Designer` 官方 (`78.79%`, `10.81M` tokens) / `AgentDropout` (`74.48%`) / `G-Designer` (`74.88%`)
* **本文方法**：
  * `DAG-DPO-ARG (Full)`：对比准确率、平均节点/边数、总 Token 消耗与省钱比例。

### 表 2：5 域 996 题标准 4 行消融表（对标 `GoAgent` Table 2）
* `DAG-DPO-ARG (Full)` vs `w/o StructDec` vs `w/o Graph-DPO` vs `w/o ALL (ARG-Designer)`。

### 图 1（可选加分实验，主表跑完后按需补充）
* **$\lambda$ 帕累托曲线**：在 `MBPP+` 与 `HotpotQA` 上扫描 $\lambda \in \{0.0, 0.05, 0.15, 0.30\}$（复用已缓存冷启动池，0 冷启动费用），展示准确率-Token 平滑权衡。

---

## 4. 一键执行命令（分域顺序跑，每域独立落盘防中断）

```bash
cd /Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent
PY=/Users/caobenhui/Documents/01工作/项目学习/ARG-Designer/.venv/bin/python

# 1. HumanEval+ (124题, ~¥0.89)
$PY experiment/run_pilot_dag_dpo_general.py --benchmark humaneval_plus --n_train 30 --n_eval 124 --min_nodes 2 --lam 0.05 --seed 42

# 2. MBPP+ (338题, ~¥1.17, 复用冷启动池)
$PY experiment/run_pilot_dag_dpo_general.py --benchmark mbpp_plus --n_train 30 --n_eval 338 --min_nodes 2 --lam 0.05 --seed 42

# 3. HotpotQA (160题, ~¥1.80, 复用冷启动池)
$PY experiment/run_pilot_dag_dpo_general.py --benchmark hotpotqa --n_train 30 --n_eval 160 --min_nodes 2 --lam 0.05 --seed 42

# 4. AQuA (214题, ~¥3.74)
$PY experiment/run_pilot_dag_dpo_general.py --benchmark aqua --n_train 30 --n_eval 214 --min_nodes 2 --lam 0.05 --seed 42

# 5. MMLU-Pro (160题, ~¥3.76)
$PY experiment/run_pilot_dag_dpo_general.py --benchmark mmlu_pro --n_train 30 --n_eval 160 --min_nodes 2 --lam 0.05 --seed 42
```

> **建议执行顺序**：按费用从低到高先跑 `HumanEval+`（¥0.89）→ `MBPP+`（¥1.17）→ `HotpotQA`（¥1.80）→ `AQuA`（¥3.74）→ `MMLU-Pro`（¥3.76），每跑完一个域立即自动保存 `pilot_summary_min2.json` 并可随时核对结果。
