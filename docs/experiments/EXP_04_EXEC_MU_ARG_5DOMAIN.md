# EXP-04 实验前对齐文档：EXEC-MU-ARG 完全体五域全量实验（先补 HotpotQA，过线后铺开剩余 3 域）

- **实验分支**：`exp/prefix-mu-arg`（不触碰 `main` 与其他仓库）
- **方法规格**：见 [SPEC_EXEC_MU_ARG_V2.md](file:///Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/SPEC_EXEC_MU_ARG_V2.md)
- **统一底座**：`qwen-flash`，`temperature=0.2`，`logprobs=True, top_logprobs=5`，`seed=42`（放行全量后补 3 种子统计）。

---

## 1. 五域数据划分与评估口径（与 EXP-01 100% 一致）

| 域 | Train/Val（用于校准与残差训练） | Held-Out Test（主表评测） | 主指标 $S$ | 当前缓存状态 |
|---|---:|---:|---|---|
| **MMLU-Pro** | 40 (32/8) | 160 | Acc | ✅ 认知强队友 200 题已缓存完毕（0 额外 API） |
| **HotpotQA** | 40 (32/8) | 160 | $0.5\,\text{EM}+0.5\,\text{F1}$（另报 EM/F1） | ⏳ 待补跑认知强队友（复用 Solo+SC，约 8 分钟） |
| **AQUA** | 40 (32/8) | 214 | Acc | ⏳ 双域过线后启动 |
| **HumanEval+** | 40 (32/8) | 124 | Pass@1 (PyExecutor) | ⏳ 双域过线后启动 |
| **MBPP+** | 40 (32/8) | 338 | Pass@1 (PyExecutor) | ⏳ 双域过线后启动 |
| **合计** | 200 | **996** | — | — |

---

## 2. 执行步骤与阶段门控

1. **第 1 步（0 API，当前执行）**：
   - 将 `FDAGNNEncoder`、`OrthoCovModule`、`LambdaAdaLN` 正式缝入 `prefix_mu_arg/exec_mu_arg.py`（`ExecFDAGNNController`）；
   - 补齐零 API 单测（验证零初始化等价性、梯度回传、拓扑编码与无泄漏）；
   - 在已缓存的 `MMLU-Pro`（200 题）上完成本地验证。
2. **第 2 步（约 8 分钟 API，需用户确认后启动）**：
   - 在 `HotpotQA` 上补跑认知分工强队友缓存（复用已有 Solo 与 SC 缓存，仅跑 4 帮手 + 分歧裁判）；
   - 验收双域统一口径门控：`EXEC-MU-ARG` 完全体双域宏平均净效用 $\bar{U}_{0.05}^{\text{macro}}$ 同时高于 `Solo-Matched`、`SC@3`、`SC@5`、`CogParallel-5` 与 `PreExec Prefix-MU-ARG`，且 HotpotQA 不低于 Solo `-0.5%`、MMLU-Pro 严格高于 Solo。
3. **第 3 步（双域过线后铺开剩余 3 域）**：
   - 依次跑完 `AQUA`（254 题）、`HumanEval+`（164 题）、`MBPP+`（378 题），汇总生成 5 域 996 题最终论文主表与消融表 `docs/experiments/EXP_04_5DOMAIN_REPORT.md`。

---

## 3. 产物保存路径（本地 `.gitignore` 屏蔽，报告入库）

- 本地缓存与权重：`魔改idea/arg-designer-agent/results/exec_mu_arg_v2/{mmlu_pro,hotpotqa,aqua,humaneval_plus,mbpp_plus}/`
- 最终报告（入库）：`docs/experiments/EXP_04_5DOMAIN_REPORT.md`
