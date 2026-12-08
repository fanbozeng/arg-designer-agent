# 第二阶段（Tier 2）实验配置：`MMLU-Pro` 种子合成扩容 + 三级防污染去污

> **所在分支**：`exp/dag-dpo-v2-pref-aug`  
> **目标**：验证在 `MMLU-Pro`（横跨 14 学科、30 题训练池覆盖不足的域）上，通过 **CoT-Self-Instruct 种子合成（+30 题） + 三级防污染漏斗（0 泄漏审计） + Tier 1 对齐训练**，能否打破 30 题天花板并超越官方 `ARG-Designer`（`75.62%`）。

---

## 1. 统一实验配置（YAML 规范）

```yaml
experiment:
  name: "DAG-DPO-ARG-v2-Tier2-MMLU-Pro"
  benchmark: "mmlu_pro"
  branch: "exp/dag-dpo-v2-pref-aug"
  seed: 42

seed_synthesis:
  seed_pool: "dataset[0:30]"          # 仅使用原 30 道训练题作种子
  target_new_queries: 30              # 扩充 +30 道经去污与一致性校验的高难跨学科题
  consistency_votes: 2                # CoT-Self-Instruct 独立前向试答次数，需全一致才入库
  llm_model: "qwen-flash"
  temperature: 0.8

decontamination_funnel:               # 硬红线：与 dataset[40:] 全部 160 道测试题比对
  level1_ngram:
    n: 8
    max_jaccard: 0.35                 # 8-gram 重合 > 0.35 直接剔除
  level2_embedding:
    model: "all-MiniLM-L6-v2"
    hard_reject_sim: 0.85             # 余弦相似度 > 0.85 直接剔除
    gray_zone_min: 0.70               # [0.70, 0.85] 送入 Level 3 LLM 终审
  level3_llm_judge:
    enabled: true                     # 判定为“换皮/语义同构”即剔除
  audit_output: "results/tier2_mmlu_pro/decontamination_audit.json"

cold_start_and_training:
  candidate_topologies: [["Chain", 2], ["Chain", 3], ["Star", 4]]
  merge_with_original_pool: true      # 合并原 30 题 + 合成 30 题 = 60 题增强池
  tier1_hparams:                      # 沿用阶段 A1 5 折 CV 最优超参
    lexicographic: true
    w_main: 1.0
    w_aux: 0.1
    dag_aug_perms: 3
    beta: 0.15
    lr_dpo: 5.0e-5
    lam_pop: 0.5
    dpo_epochs: 10
```

---

## 2. 精确 API 调用量与人民币费用预算（`qwen-flash`）

| 步骤 | 具体内容 | 预估 API 次数 | 预估费用 |
| :--- | :--- | :---: | :---: |
| **1. 种子合成 + 一致性过滤** | 合成 ~40 道候选题 × (1 次生成 + 2 次独立试答) | `~120` 次 | `~¥0.12` |
| **2. 三级防污染终审（Level 3）** | 仅灰区 `[0.70, 0.85]` 候选题调 LLM 复核（Level 1/2 全本地 0 费用） | `~10` 次 | `~¥0.01` |
| **3. 合成题冷启动** | 通过去污的 30 道新题 × `[Chain-2, Chain-3, Star-4]`（21 次/题） | `630` 次 | `~¥0.77` |
| **4. 合并 60 题本地训练** | 纯本地 PyTorch 训练 `Full-v2 (Tier 1+2)` | **`0` 次** | **`¥0.00`** |
| **5. `MMLU-Pro` 160 题测试集评测** | 160 题 × ~5 次/题 | `~800` 次 | `~¥1.00` |
| **阶段 B 合计** | — | **`~1,560` 次** | **`~¥1.90 元`** |
