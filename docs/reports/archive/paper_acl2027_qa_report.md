# 工作二（OrthoDAG）ACL 2027 投稿前质检验收报告（QA Report — Final PASS）

- **被检工程**：`/Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/paper_acl2027/`（分支 `exp/dag-dpo-v2-pref-aug`）
- **对照基准**：`arg-designer-agent/paper_ijcai27_en/`（`main.tex` + `appendix.tex`）
- **验收轮次**：**第 3 轮终检（Round 3 / 5）**
- **最终结论**：**✅ ALL PASS（6 / 6 项硬性验收标准全部通过，准予放行结束）**

---

## 一、6 项硬性验收标准演进与最终核对表

| # | 验收标准 | Round 1 | Round 2 | **Final (Round 3)** | 最终核验证据 |
| :-: | :--- | :-: | :-: | :-: | :--- |
| 1 | **全局一致性（GCS）** | PASS | PASS | **PASS** | `paper_acl2027/main.tex` + `appendix_content.tex` 与源稿 `paper_ijcai27_en/main.tex` + `appendix.tex` 全部百分比、表格数值、公式与提升幅度逐项比对**差集为空（零误差）**。 |
| 2 | **编译与排版** | FAIL | FAIL | **PASS** | `arg-designer-agent/paper_acl2027/main.pdf`（5.22 MiB，共 **19 页**）最新编译通过：**正文严格 8 页**（`p.1` Intro → `p.8` Related Work & Conclusion，`p.9` 起不计页数）；`main.log`/`main.blg` **零 Fatal Error、零 `Overfull \hbox`、零 `Undefined citation/reference`、零 `??`、零 `Missing character`**；12 张图唯一无重复且全纯英文（`fig10` 0 CJK）；19 张 `booktabs` 表（含 `tabularx` 重排后的 Table 5 / Table 17）清晰可读；所有附录交叉引用（`Figure 4`/`5`/`6`）与单栏 Appendices A–M 排版紧凑无孤立标题。 |
| 3 | **双盲匿名性** | PASS | PASS | **PASS** | 启用 `\usepackage[review]{acl}` 与 `\author{Anonymous ACL Submission}`；`.tex`、`custom.bib`、`main.pdf` 全文与 PDF Metadata（`Creator: LaTeX with hyperref`, `Producer: xdvipdfmx (0.1)`）零作者实名、单位、致谢、本地路径、真实仓库链接或旧会议名（IJCAI）泄露。 |
| 4 | **学术英文与去 AI 味** | PASS | PASS | **PASS** | `unslop-academic-writing` (`slop_check.py`) 对 `main.tex` 与 `appendix_content.tex` 均报 **`0.0 (clean)`**，零高频 AI 套词，破折号已收敛，句式自然克制。 |
| 5 | **BibTeX 与零幻觉** | PASS | PASS | **PASS** | `bibtex-hygiene` (`bib_lint.py`) **0 errors / 0 warnings**，30/30 条闭环引用（0 重复、0 缺字段、0 漏引、0 悬空），所有专有名词与缩写均加 `{}` 保护；联网实名核验 `gtd2026`（ACL'26 正式版 DOI `10.18653/v1/2026.acl-long.1764`）、`topodim2026`、`cang2026graphgrpo`、`li2026argdesigner`、`wang2025agentdropout`、`wang2025anymac`、`shen2025eiblearner`、`ke2025maszero`、`jiang2026agentqmix`、`suwannapichat2026rgadesigner` 作者实名与顺序 **100% 真实无幻觉**。 |
| 6 | **ACL 结构完备** | PASS | PASS | **PASS** | 正文 6 大核心章节完备且严格 8 页；不计页数的 `Limitations`（4 条诚实具体边界）、`Ethics Statement`、`Reproducibility Statement`、`References` 与单栏 `Appendices A–M` 齐全。 |

---

## 二、3 轮质检闭环修复留痕

1. **Round 1 → Round 2（打回修复 5 类排版硬伤）**：
   - 基于 `docs/figures/fig10_case_orthodag_topconf.svg` 将全中文案例图忠实英文化高分重绘至 `paper_acl2027/figures/fig10_case_orthodag_topconf.png`（0 CJK，原文件未动）；
   - 删除附录中与正文 Page 7 完全重复的 3 张图（`fig_transfer_generalization.png`、`fig_robustness_5domains_true.png`、`fig_isotoken_orthogonality.png`）；
   - 将微缩不可读的 Table 5（`tab:app_roles`）与 Table 17（`tab:app_cases`）改写为 `tabularx{\textwidth}`（8pt 自动换行清晰可读）；
   - 引入 `needspace` 消除页底 3 处孤立附录标题；重排 Eq. (9) 将 `Overfull \hbox` 全篇清零；修正 Abstract 负号断行、`>>>` 法文书名号、双层括号 `\citep`→`\citealp` 及 5 处破折号。
2. **Round 2 → Round 3（拦截并修复 3 处 `\r` 转义损坏引用）**：
   - 修复 `appendix_content.tex` 中被 `\r` 损坏的 3 处交叉引用（`effig:transfer`/`effig:robust`/`effig:isotoken` → `Figure 5` / `Figure 4` / `Figure 6`）；
   - 修复 `main.tex:332` 最后 1 处括号内嵌套 `\citep{liu2023evalplus}` → `\citealp{liu2023evalplus}`。
3. **安全红线复核**：
   - 仓库 `arg-designer-agent` 始终保持分支 `exp/dag-dpo-v2-pref-aug`，未切分支、未 `git push`；
   - `paper_ijcai27_en/` 与 `docs/figures/` 原文件均完整保留、未被修改。

---

## 三、待作者最终确认事项（零造假红线说明）

- 本稿件基于已定稿的英文 `paper_ijcai27_en/` 100% 忠实迁移，全篇无遗留 `[TODO]` 占位符；
- 仅附 2 项常规投稿前核查提示（与源稿一致）：
  1. 商业大模型标识（`qwen-flash`、`qwen-plus`、`DeepSeek-V4.1-Flash`）：投稿前可按 ACL 2027 惯例补充各商业 API 的精确版本快照或调用日期；
  2. `Table 1` / `Table 6` 中 `Complete` 在 `MBPP+` 上的 Token 标注为 `~1.38M*`（按续跑 `222` 题实测 Token 与 `3,361` 次总 API 等比外推，已在 Appendix C 透明注明）。
