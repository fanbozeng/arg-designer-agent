# IJCAI 2027 终审质检与工作一对账报告（工作二 OrthoDAG）

- **目标工程**：`paper_ijcai27_en/`（分支：`exp/dag-dpo-v2-pref-aug`）
- **事实源对齐**：与工作一 SparoDAG 最新版（`GDesigner` 分支 `exp/dagma-edge-grpo` commit `0dcd1cc`）及工作二最新中文稿 `docs/reports/paper_draft_zh_v2.md` 100% 数值与图表口径对齐
- **最终结论**：**ALL PASS (6/6)**

---

## 1. 六项硬指标验收清单与实测证据

| # | 质检维度 | 实测结果 | 状态 |
|---|---|---|---|
| 1 | **全局一致性 & 工作一对账** | `Vanilla (T=0)` MBPP+ 修正为 `72.19%`（5 域宏均 `70.56% EM / 73.82% F1`）；主表与 Token 表已彻底移除估算项 `Complete (~3.75M*)`（16 个对比基线，14 个多智能体 Pareto）；MMLU-Pro 隐蔽对抗扩展至完整 11 方法（补齐 `GPTSwarm`、`AgentPrune`、`AgentDropout`）；迁移图升级为双强底座（`qwen-plus` + `DeepSeek-V4.1-Flash`）；正文与附录 `Table S1–S16 / Figure S1–S6` 显式文字锚点 100% 闭环 | **PASS** |
| 2 | **IJCAI 7+2 硬线与模板合规** | `ijcai27.sty` 与 `named.bst` 零改动；`/opt/homebrew/bin/tectonic --keep-logs` 编译 `main.tex` 与 `appendix.tex` 均为 0 Fatal Error、0 `??`、0 Undefined、**0 Overfull `\hbox`/`\vbox`**、0 float-only 警告；`main.pdf` 严格 **9 页**（P1–P7 正文含 `Conclusion, Limitations, and Reproducibility`，P8–P9 仅含 `Ethics Statement`、`Use of AI Statement` 与 30 条 `References`）；`appendix.pdf` **8 页**（P1–P3 双栏 A–F + P4–P8 单栏 G–M，无叠字、无空白孤页）；`Type3` 字体数 **0**（10 张矢量 PDF 全部 `pdf.fonttype=42` + 2 张 300 DPI RGB PNG）；已写入 `/TemplateVersion (IJCAI.2027.1)` | **PASS** |
| 3 | **双盲匿名性** | 全文与 PDF Metadata 扫描：0 实名、0 机构/致谢、0 本地路径（`/Users/`、`caobenhui`）、0 GitHub URL、0 中文字符残留；已开启 `\author{Anonymous Submission}` 与 `\linenumbers` | **PASS** |
| 4 | **学术英文与去 AI 味** | `unslop-academic-writing` (`slop_check.py`)：`main.tex` 得分 **0.0 (clean)**（`em_dashes=0.0`，0 无证据段），`appendix.tex` 得分 **0.0 (clean)**；`avoid-ai-writing` (`detect.js --context technical`)：`main.tex` 得分 **0 (Clean)**（`issues=[]`，Tier1/2/3 与套式结构均为 0） | **PASS** |
| 5 | **BibTeX 卫生与真实性核验** | `bib_lint.py`：30 条文献 **0 errors, 0 warnings**（已修正 `gtd2026`、`topodim2026` 作者顺序，将 `cang2026graphgrpo` 升级为 ACL 2026 Findings + DOI `10.18653/v1/2026.findings-acl.1010`，补齐 `liu2023evalplus` `{Rigorous}` 大小写保护）；`verify_citations.py` 逐条交叉核验 Crossref/OpenAlex/arXiv：28 条直接匹配 + `zhuge2024gptswarm`（ICML'24 标题前缀差异已人工确认）+ `mitchell2023cdpo`（Stanford cDPO 经典技术报告，非 Crossref 索引灰文献，真实存在） | **PASS** |
| 6 | **IJCAI 2027 投稿完备性** | Title（15 词）与 Abstract（189 词 $\le 200$ 词）适配 ChairingTool；`Limitations` 与 `Reproducibility` 完整置于第 7 页内；`Ethics Statement` 与 `Use of AI Statement` 齐全置于第 8 页；独立技术附录 `appendix.pdf`（Sections A–M、Algorithm 1、PyTorch 伪代码、Propositions 1–2 证明、Tables S1–S16、Figures S1–S6）无跨文件 `\ref` | **PASS** |

---

## 2. 本轮关键修复留痕

1. **图件重绘与 Type 42 矢量化**（`docs/figures/` & `paper_ijcai27_en/figures/`）：
   - 全局配置 `pdf.fonttype=42` / `ps.fonttype=42`，消除全部 `/Type3` 字体（`fig_framework_architecture.pdf` 替换为 300 DPI 不透明 RGB PNG）。
   - `fig_pareto_mas_per_dataset.pdf`：移除 `Complete`，对齐为 14 种 MAS 方法 + 统一 EM 口径。
   - `fig_transfer_generalization.pdf`：Panel (a) 升级为双强底座对比（`qwen-plus` + `DeepSeek-V4.1-Flash`）。
   - `fig_robustness_5domains_true.pdf`：Panel (b) 升级为完整 11 方法对抗帕累托前沿并消除 `ARG-Designer` / `OrthoDAG` 标签碰撞。
2. **排版与合规精修**（`main.tex` & `appendix.tex`）：
   - 修正原版将 `Reproducibility` 错置于第 8 页的问题，将其完整移入第 7 页 `Section 6`，并于第 8 页补齐 `Use of AI Statement`。
   - 将 `main.tex` 浮动体参数收紧至 `\setcounter{dbltopnumber}{2}` / `\dbltopfraction=0.76`，彻底消除第 6 页 `Overfull \vbox` 与纯浮动页警告。
   - 将 `appendix.tex` 升级为 `Table S1–S16` / `Figure S1–S6` 规范编号，并采用前段双栏（Sections A–F）+ 后段单栏（Sections G–M）混排，彻底消除双栏满宽表格堆叠与标题错位。

---

## 3. ChairingTool 投稿元数据摘要

- **Title (15 words)**：
  `OrthoDAG: Autoregressive Multi-Agent DAG Topology Generation via Orthogonal Information Gain and Gradient-Balanced Preference Alignment`
- **Abstract (189 words, $\le 200$ words)**：可直接从 `main.tex` `\begin{abstract}` 拷贝纯文本版粘贴至 ChairingTool。
- **上传文件**：
  - Main Paper: `paper_ijcai27_en/main.pdf`（9 页：7 页正文 + 2 页声明与参考文献）
  - Technical Appendix: `paper_ijcai27_en/appendix.pdf`（8 页，独立编译）
  - Supplementary Code Archive: 投稿前请清理 `.git`、本地路径与 API 密钥后打包上传。
