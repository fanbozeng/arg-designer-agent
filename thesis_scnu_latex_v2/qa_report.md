# 华南师范大学硕士学位论文盲审级终审与验收报告（`thesis_scnu_latex_v2`）

- **审查范围**：全书 125 页完整 LaTeX 工程（`scnuthesis.cls`、`main.tex`、`frontmatter/*`、`chapters/ch01–ch06`、`backmatter/*`、`figures/*`），对照工作一仓库（`GDesigner` `exp/dagma-edge-grpo`）、工作二仓库（`arg-designer-agent` `exp/dag-dpo-v2-pref-aug`）及平台源码（`TopoOpt-MAS/`）开展四路并行核查与精修。
- **编译环境**：`/opt/homebrew/bin/tectonic --keep-logs main.tex`（退出码 `0`）
- **总体验收结论**：**工程与学术内容 ALL PASS（仅余作者个人待填信息与 2 处平台截图可选优化）**

---

## 一、最终编译与排版质检实测指标

| 质检维度 | 实测结果 | 状态 |
|---|---|---|
| 总页数与分页结构 | **125 页**（封面/英文扉页/答辩证明 + 罗马页码中英文摘要与三份目录 + 阿拉伯页码六章正文、参考文献、附录 A–C、致谢、研究成果 + 末页原创性与授权声明） | **PASS** |
| `Overfull \hbox` / `Overfull \vbox` | **0 条**（全书 125 页零行宽溢出、零表高溢出） | **PASS** |
| `LaTeX Warning` / `hyperref Warning` | **0 条**（表 2.1 `Float too large`、致谢书签 `\quad`、封面 `@page.1/@page.2` 重复锚点已全部清零） | **PASS** |
| `Underfull \hbox (badness 10000)` | **0 条** | **PASS** |
| 未定义引用 / `??` / 交叉引用闭环 | **0 处 `??`**、**0 未定义引用**、**41/41 参考文献顺序编码 100% 严序闭环** | **PASS** |
| 视觉渲染抽检（11 个关键页） | 中文封面、中文摘要加粗、目录首页页脚、表 2.1、图 3.5 重绘案例图、图 5.2 四层架构图、表 5.1 单页 19 接口、图 5.3 六表 E-R 图、国标参考文献、附录 C 与末页声明均已 PDFKit 渲染目视通过 | **PASS** |

---

## 二、本轮四路并行审查核心修复留痕

### 1. 盲审与行文审查（`frontmatter/`、`ch01`、`ch02`、`ch06`）
- **中英文摘要与第 1/6 章全量对账**：同步第三章 14 种基线、6 组层级消融+随机稀疏对照、AIME 71.67%（省 36.3% Token）与 4 方法发言语义正交；同步第四章 16 组基线（去 `Complete` 估算行）、2.103M 恒定参数、MMLU-Pro 11 方法对抗 `74.58%±0.29%`（1.16M）、双强底座迁移（`qwen-plus` 90.32% / `DeepSeek-V4.1` 79.59%）及全量配对 Bootstrap 精确口径。
- **表 2.1 溢出与断行修复**：调整表 2.1 行距与列宽彻底消除 `Float too large by 11.22pt`；修正第 2 章笔误（“矩阵 $\mathbf{X}$ 中存在近共线或重复行向量”），为长代码串补齐 `\allowbreak{}`，上述 5 个文件实现 **0 编译告警**。

### 2. 实验数据、图表与第 3 章案例图取证重绘（`ch03`、`ch04`、`appendix`、`figures/`）
- **原始日志取证并重绘 3 张高清案例图**（`w1_fig5_case_sparodag_topconf.png`、`w1_fig5c_case_humaneval68.png`、`w1_fig5d_case_mmlu7279.png`）：
  - 核查 `GDesigner/logs/humaneval-plus/hep_dagma_grpo_prune_seed42.log` 证实：`HumanEval/68` R3 真实空间边为 `Prog*→Alg, Prog*→Bug, PM→Bug`，被跳过的实为 **`Test`**（锚点 `Prog*` 全程 3 轮均激活，严格符合 AGPP 无条件免剪枝定义）；
  - 核查 `GDesigner/logs/mmlu_pro/mmlu_pro_dagma_grpo_prune_seed42.log` 证实：`MMLU-Pro 7279` $N=5$ 池第 5 角色实为 **`Lawyer`**（非 `Hist`），并同步修正 R1/R2 真实连边与表 3.5 的 G-Designer 逐轮边数 `[8, 6]`。
- **清理残留口径与溢出**：修正 `ch03_sparodag.tex` L202 RQ2 残留的旧 `Graph-GRPO` 括号、L382 对齐 5 域统一终态下限表述、统一 `ch04_orthodag.tex` $\mathrm{ddof}$ 正体排版、补齐附录 B 10 角色池第 10 个角色 `Wiki Searcher`，并彻底清零第 3/4 章与附录全部 Overfull。

### 3. 第 5 章系统平台源码对齐与 TikZ 修复（`ch05_platform.tex`）
- **对照 `TopoOpt-MAS` 全部源码核验纠偏**：修正表 5.4 913 题组成（4 项核心基准 + AIME 25/26 与 GPQA-Diamond，不含 MBPP+）、如实界定界面中 `Knowlegable Expert` 键名、统一路由参数 `{dataset_id}`/`{ckpt_id}`、修正对抗压测为“同题同步对照调用”、图 5.1 改用规范 UML 角色继承箭头。
- **彻底清理 L234 裸露 `[TODO]`**：改写为诚实规范的“双模式工程边界与在线权重热加载扩展设计”小节，与第 6 章形成闭环。
- **彻底修复表 5.1 溢出与 2 处严重 TikZ 重叠**：重构表 5.1 列宽使全部 19 行接口齐整落于单页（消除 48.87pt 溢出）；重调图 5.2（四层架构图）与图 5.3（6 表 E-R 图）盒距与局部行距，消除原版文字与白框遮挡，第 5 章达成 **0 Overfull、0 Underfull**。

### 4. 华南师大模板与 GB/T 7714-2015 参考文献精修（`scnuthesis.cls`、`acknowledgement.tex`、`references.tex`）
- **`scnuthesis.cls`**：修复中文封面 `导师姓名及职称` 11.64pt 溢出及冒号字号、修复 `cnabstract`/`scnuprop` 显式 `\songti` 导致 macOS 下中文摘要加粗失效问题、修复目录/表目录/图目录首页缺失 `第 X 页` 页脚、为封面启用 `pageanchor=false` 消除 `@page.1/2` 重复锚点、修复末页原创性声明日期左对齐错位并补齐中英文摘要 PDF 书签。
- **`backmatter/references.tex`**：按国标 **GB/T 7714-2015** 将 41 条外文作者姓氏统一大写、为全部 `[EB/OL]` 补齐访问日期 `[2026-12-20]`、修正 `[19] ke2025maszero` 研讨会官方全称（`Scaling Environments for Agents (SEA)`）、升级 `[9] shen2025eib` 为 EMNLP 2025 正式出处、补齐 3 篇 EMNLP 会议全称并清理非原文括号缩略语与 `(Oral)`。

---

## 三、作者个人待填与答辩前终检清单（留给作者本人处理）

### 1. 🔴 送盲审前必须清除的 2 处可见 `[TODO]`（当前会直接印在成果页 PDF 中）
- `backmatter/achievements.tex:39`：核对学院对“拟投稿/等级栏”口径要求后，删除 `[TODO: 论文最终投稿状态与等级栏填写口径请按学院答辩前最新要求核对。]`。
- `backmatter/achievements.tex:52`：将 `[TODO: 请作者据实补充攻读学位期间所获奖项及其他科研成果情况。]` 替换为实际获奖情况或“无。”。

### 2. 🟠 封面、扉页与答辩证明个人信息占位符（`main.tex` & `frontmatter/defense_cert.tex`）
- `main.tex:16–17`：`\scnuclc{}`（如 `TP391`）、`\scnuudc{}`（如 `004.8`，按学院要求填写或留空）。
- `main.tex:19–20`：`\scnustudentid{202X02XXXX}`（真实学号）、`\scnudegreetype{专业学位}`（核对专硕/学硕）。
- `main.tex:30–31`：`\scnuauthorcn{待填写}`、`\scnuauthoren{Your Name}`（中英文姓名）。
- `main.tex:33–36`：核对华师大最新专硕封面要求，确认栏名是“专业领域”还是“学科专业”，专业名是否写“电子信息（计算机技术）”。
- `main.tex:43–44`：`\scnusupervisorcn{待填写\quad 教授}`、`\scnusupervisoren{Prof. Advisor Name}`（导师中英文姓名与职称）。
- `main.tex:46–48`：确认毕业年月 `\scnudatecn` / `\scnudateen` 与答辩日期 `\scnudefensedate{2027~年~5~月~XX~日}`。
- `frontmatter/defense_cert.tex:4–10`：答辩后补齐答辩委员会主席、成员及秘书真实姓名、职称与单位。

### 3. 🟡 成果状态、致谢、平台截图与盲审开关确认项
- `backmatter/achievements.tex:23, 25, 46`：按实际投稿进度更新两篇核心论文的投稿状态/会议名/时间，如有软著、专利或参与课题可补至第二项。
- `backmatter/acknowledgement.tex:14–20`：当前为通用不具名致谢；正式归档版（`blind=false`）可补充导师、课题组同门与家人的具体致谢。
- **第 5 章平台截图可选重截**：`figures/fig_platform_workbench_dark.png`（图 5.5）仍为接入 6 大题库前的旧版界面截图，建议在现行前端深色模式下重截以与图 5.4 代际一致；图 5.4 若重截可待右下角 Toast 消失后截取以完整露出底部对比卡片。
- **送审/归档切换**：盲审送审前将 `main.tex:12` 改为 `blind=true` 重编并核查 PDF 元数据；终稿归档切回 `blind=false` 并在打印后完成《答辩合格证明》及末页《原创性声明/使用授权声明》手写签名。
