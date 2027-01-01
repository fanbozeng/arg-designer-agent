# 华南师范大学硕士学位论文 LaTeX 模板（计算机学院 2026 版 1:1 复刻）

本工程基于华南师范大学计算机学院硕士学位论文终稿排版规范 1:1 复刻，同时支持 **macOS（tectonic / XeLaTeX）**、**Windows（TeX Live / MiKTeX）** 与 **Overleaf（XeLaTeX）** 无缝编译。

## 目录结构

- `scnuthesis.cls`：华南师范大学硕士学位论文核心样式类文件（封面、英文扉页、答辩证明、罗马/阿拉伯双页码、奇偶交替页眉与页脚横线、中文章节号、三线表、图/表/总目录、末页原创性与授权声明）
- `main.tex`：主控文件（集中配置个人信息、题目、专业学位/学术学位、打印双面/电子单面/盲审开关）
- `frontmatter/`：`defense_cert.tex`（答辩合格证明）、`abstract_cn.tex`（中文摘要）、`abstract_en.tex`（英文摘要）
- `chapters/`：`ch01_intro.tex` 至 `ch06_conclusion.tex` 六章正文
- `backmatter/`：`references.tex`（GB/T 7714-2015 参考文献）、`appendix.tex`（附录 A–C：超参数配置、提示词规范、压力诊断与单案例放大图）、`acknowledgement.tex`（致谢）、`achievements.tex`（研究成果 7 列表格）
- `figures/`：华南师范大学官方矢量校名 `scnuname.pdf` 及全论文 27 张高清配图（另含 6 幅原生 TikZ 矢量图）

## 常用开关（编辑 `main.tex` 顶部）

1. **修改个人信息**：直接在 `main.tex` 顶部修改 `\scnuauthorcn`、`\scnustudentid`、`\scnusupervisorcn` 等字段即可，封面、扉页、页眉、答辩证明会自动联动更新。
2. **切换学位类型**：`\scnudegreetype{专业学位}` 或 `\scnudegreetype{学术学位}`。
3. **切换双面打印 / 单面阅读 / 盲审模式**：修改 `\documentclass[twoside=true, blind=false]{scnuthesis}`。

## 编译命令

- **macOS 本地（tectonic）**：
  ```bash
  cd thesis_scnu_latex_v2
  tectonic main.tex
  ```
- **Overleaf**：将 `thesis_scnu_latex_v2/` 打包成 `.zip` 上传至 Overleaf，在左上角 `Menu -> Compiler` 中选择 **`XeLaTeX`** 即可一键编译。
