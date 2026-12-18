# EXP-67 实验前对齐文档：`GTD`（ACL 2026 主会，Guided Topology Diffusion）全量 5 域 996 题对齐复现

> **状态**：已获用户确认（“可以把这个跑了也”），严格遵守 `AGENTS.md` 第 4 节规范  
> **撰写日期**：2026-12-18

---

## 1. 分支与代码版本
- **当前 Git 分支**：`exp/dag-dpo-v2-pref-aug`（基于 `HEAD a50f29e`）
- **官方原始仓库（只读引用、零改动）**：`/Users/caobenhui/Documents/01工作/项目学习/diffusion_agent-main`（Eric Hanchen Jiang et al., *Dynamic Generation of Multi-LLM Agents Communication Topologies with Graph Diffusion Models*, **ACL 2026 Main**）
- **新建统一运行脚本**：`experiment/run_exp67_gtd_5domains.py`

---

## 2. 忠实还原与严格防泄题口径

| 阶段 | 官方 `GTD` 配置（100% 忠实还原） | 数据范围与公平对齐 |
| :--- | :--- | :--- |
| **Phase 1：图-收益对采样** | 6 种基线拓扑（`fully_connected` / `chain` / `star` + 3 个 `random`），按官方 `run_humaneval.sh` 默认 `--gtd-datagen-limit 10` 每域采样 60 条 `(graph, condition, node_features, utility, cost)` | 严格取前 **10 道训练题**（位于前 40 题训练集内，**0 泄题**） |
| **Phase 2：双模型训练** | 官方 `ProxyRewardModel`（GNN 预测 `utility` 与边数 `cost`）+ `GTDFramework`（离散图扩散 `ConditionalDiscreteGraphDiffusion`, `steps=50`, `epochs=15`） | 纯本地 Mac CPU 训练（**0 API**，每域约 15–20 秒） |
| **Phase 3：引导扩散推理** | 官方 `gtd_framework.generate_graphs(..., use_guidance=True)`（`num_candidates_per_step=5`, `macp_weights={'utility': 1.0, 'cost': -0.1}`），按官方 `check_cycle` 规则无环化后投入统一 `TestGraph` 执行 | 全量 5 域 **996 题 Held-Out**：`HumanEval+`(124)、`MBPP+`(338)、`MMLU-Pro`(160)、`AQuA-RAT`(214)、`HotpotQA`(160) |

---

## 3. 模型与 API 配置
- **主力 LLM**：`qwen-flash`
- **API 端点（`BASE_URL`）**：`https://ws-bjx663zx7bwrmebc.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`（仅从 `.env` 读取）
- **统一受控参数**：`temperature = 1.0`、`enable_thinking = false`、`max_tokens = 1000`、`num_rounds = 2`、`seed = 42`
- **公平对齐**：代码域均由官方 `evalplus.evaluate` 判 **Strict Plus Pass@1**（启用 `MBPP+ assert` 解析修复）；`HotpotQA` 沿用同修复口径原生 `HotpotQAPromptSet`；严格分离训练 Token 与 Held-Out 推理 Token。
- **预估消耗与耗时**：Phase 1（5 域×60 图 ≈ 3,000 次 API）+ Phase 3（996 题 ≈ 10,900 次 API）合计约 **13,900 次 `qwen-flash` API**（约 ¥10 元），耗时约 **40–45 分钟**（每 25 题自动存盘断点续跑）。

---

## 4. 产物保存路径（不入 Git 库）
- `results/exp67_gtd_5domains/{humaneval_plus,mmlu_pro,mbpp_plus,aqua,hotpotqa}/` 及合并 `summary_5domains.json`
- **实验报告（完成后入库）**：`docs/experiments/EXP_67_GTD_ACL2026_FULL_5DOMAINS_REPORT.md`
