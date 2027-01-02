% !TeX program = xelatex
% ==============================================================================
% scnuthesis.cls
% 华南师范大学硕士学位论文 LaTeX 模板（1:1 对齐 2026 计算机学院硕士学位论文规范）
% 支持 macOS (tectonic / XeLaTeX)、Windows (TeX Live / MiKTeX) 与 Overleaf (XeLaTeX)
% ==============================================================================
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{scnuthesis}[2026/12/24 v2.0 SCNU Master Thesis Class]

\RequirePackage{kvoptions}
\SetupKeyvalOptions{family=scnu, prefix=scnu@}
\DeclareBoolOption[true]{twoside}   % 默认双面打印 openright（符合华师大硕士学位论文排版规范）
\DeclareBoolOption[false]{blind}    % 盲审模式开关（true 时自动隐藏个人/导师/学院/答辩证明/致谢/声明与 PDF 元数据）
\ProcessKeyvalOptions*

\ifscnu@twoside
  \PassOptionsToClass{twoside, openright}{ctexbook}
\else
  \PassOptionsToClass{oneside, openany}{ctexbook}
\fi

\LoadClass[zihao=-4, UTF8, a4paper, fontset=none]{ctexbook}

% ---- 基础字体与跨平台回退（禁用 macOS 缺失 /ToUnicode 的 STHeiti / STFangsong） ----
\RequirePackage{iftex}
\RequirePackage{fontspec}
\IfFontExistsTF{Songti SC}{
  \setCJKmainfont[
    BoldFont = {Songti SC Bold},
    ItalicFont = {Kaiti SC}
  ]{Songti SC}
  \IfFontExistsTF{PingFangSC-Semibold}{
    \setCJKsansfont[
      UprightFont = {PingFangSC-Regular},
      BoldFont = {PingFangSC-Semibold}
    ]{PingFangSC-Regular}
    \setCJKmonofont{PingFangSC-Regular}
    \setCJKfamilyfont{zhhei}[
      UprightFont = {PingFangSC-Semibold},
      BoldFont = {PingFangSC-Semibold}
    ]{PingFangSC-Semibold}
  }{
    \setCJKsansfont[
      BoldFont = {PingFang SC Semibold}
    ]{PingFang SC}
    \setCJKmonofont{PingFang SC}
    \setCJKfamilyfont{zhhei}[UprightFont = {PingFang SC Semibold}, BoldFont = {PingFang SC Semibold}]{PingFang SC}
  }
  \setCJKfamilyfont{zhsong}[BoldFont = {Songti SC Bold}]{Songti SC}
  \setCJKfamilyfont{zhkai}[BoldFont = {Kaiti SC Bold}]{Kaiti SC}
  \setCJKfamilyfont{zhfs}[BoldFont = {Songti SC Bold}]{Songti SC}
}{
  \IfFontExistsTF{SimSun}{
    \setCJKmainfont[AutoFakeBold=2.5, ItalicFont=KaiTi]{SimSun}
    \setCJKsansfont[AutoFakeBold=2.0]{SimHei}
    \setCJKmonofont{FangSong}
    \setCJKfamilyfont{zhsong}[AutoFakeBold=2.5]{SimSun}
    \setCJKfamilyfont{zhhei}[AutoFakeBold=2.0]{SimHei}
    \setCJKfamilyfont{zhkai}{KaiTi}
    \setCJKfamilyfont{zhfs}{FangSong}
  }{
    \setCJKmainfont[BoldFont=FandolSong-Bold, ItalicFont=FandolKai-Regular]{FandolSong-Regular}
    \setCJKsansfont[BoldFont=FandolHei-Bold]{FandolHei-Regular}
    \setCJKmonofont{FandolSong-Regular}
    \setCJKfamilyfont{zhsong}[BoldFont=FandolSong-Bold]{FandolSong-Regular}
    \setCJKfamilyfont{zhhei}[BoldFont=FandolHei-Bold]{FandolHei-Regular}
    \setCJKfamilyfont{zhkai}{FandolKai-Regular}
    \setCJKfamilyfont{zhfs}{FandolSong-Regular}
  }
}
\DeclareRobustCommand*{\songti}{\CJKfamily{zhsong}}
\DeclareRobustCommand*{\heiti}{\CJKfamily{zhhei}}
\DeclareRobustCommand*{\kaishu}{\CJKfamily{zhkai}}
\DeclareRobustCommand*{\fangsong}{\CJKfamily{zhfs}}
\IfFontExistsTF{Times New Roman}{
  \setmainfont{Times New Roman}
}{
  \IfFontExistsTF{TeX Gyre Termes}{
    \setmainfont{TeX Gyre Termes}
  }{}
}
\IfFontExistsTF{Arial}{
  \setsansfont{Arial}
}{}
\IfFontExistsTF{Menlo}{
  \setmonofont[Scale=0.86]{Menlo}
}{
  \IfFontExistsTF{Courier New}{
    \setmonofont[Scale=0.88]{Courier New}
  }{}
}

% ---- 核心宏包 ----
\RequirePackage[
  a4paper,
  top=25.4mm,
  bottom=25.4mm,
  left=30mm,
  right=30mm,
  headheight=14pt,
  headsep=6mm,
  footskip=10mm
]{geometry}
\RequirePackage{amsmath, amssymb, amsthm, mathtools}
\RequirePackage{graphicx}
\RequirePackage{booktabs, multirow, array, tabularx, longtable, makecell}
\RequirePackage{xcolor}
\RequirePackage{fancyhdr}
\RequirePackage{caption}
\RequirePackage{tocloft}
\RequirePackage{enumitem}
\RequirePackage{fvextra}
\RequirePackage{url}
\RequirePackage{tikz}
\usetikzlibrary{positioning, shapes.geometric, arrows.meta, fit, calc}
\RequirePackage[numbers, sort&compress, super, square]{natbib}
\RequirePackage[hidelinks, bookmarksnumbered=true]{hyperref}

\urlstyle{same}
\graphicspath{{figures/}}

% ---- 行距与段落缩进（小四宋体，1.5 倍行距，首行缩进两字） ----
\linespread{1.42}\selectfont
\setlength{\parindent}{2\ccwd}
\setlength{\parskip}{0pt}
\raggedbottom
\emergencystretch=2em

% ---- 章节标题样式（符合华南师范大学计算机学院硕士学位论文规范） ----
\ctexset{
  secnumdepth = 3,
  tocdepth = 2,
  contentsname = {目\quad 录},
  listtablename = {表\ 目\ 录},
  listfigurename = {图\ 目\ 录},
  bibname = {参考文献},
  chapter = {
    name = {第,章},
    number = \chinese{chapter},
    format = \centering\zihao{3}\heiti\bfseries,
    aftername = \hspace{1em},
    beforeskip = 12pt,
    afterskip = 18pt,
    pagestyle = mainbody,
  },
  section = {
    format = \raggedright\zihao{4}\heiti\bfseries,
    aftername = \hspace{0.8em},
    beforeskip = 14pt,
    afterskip = 8pt,
  },
  subsection = {
    format = \raggedright\zihao{-4}\heiti\bfseries,
    aftername = \hspace{0.8em},
    beforeskip = 10pt,
    afterskip = 6pt,
  },
  subsubsection = {
    format = \raggedright\zihao{-4}\heiti\bfseries,
    aftername = \hspace{0.6em},
    beforeskip = 8pt,
    afterskip = 4pt,
  },
}

% ---- 图表、公式编号与标题格式（图 3.1 / 表 3.1 / (3.1)） ----
\renewcommand{\thefigure}{\thechapter.\arabic{figure}}
\renewcommand{\thetable}{\thechapter.\arabic{table}}
\renewcommand{\theequation}{\thechapter.\arabic{equation}}

\DeclareCaptionFont{wuhao}{\zihao{5}\songti}
\captionsetup{
  font=wuhao,
  labelsep=quad,
  skip=6pt,
  justification=centering
}
\captionsetup[table]{position=top}
\captionsetup[figure]{position=bottom}

% ---- 目录、表目录、图目录格式 ----
\renewcommand{\cfttoctitlefont}{\hfill\zihao{3}\heiti\bfseries}
\renewcommand{\cftaftertoctitle}{\hfill}
\renewcommand{\cftlottitlefont}{\hfill\zihao{3}\heiti\bfseries}
\renewcommand{\cftafterlottitle}{\hfill}
\renewcommand{\cftloftitlefont}{\hfill\zihao{3}\heiti\bfseries}
\renewcommand{\cftafterloftitle}{\hfill}
\setlength{\cftbeforetoctitleskip}{8pt}
\setlength{\cftaftertoctitleskip}{16pt}
\setlength{\cftbeforelottitleskip}{8pt}
\setlength{\cftafterlottitleskip}{16pt}
\setlength{\cftbeforeloftitleskip}{8pt}
\setlength{\cftafterloftitleskip}{16pt}

\renewcommand{\cftchapfont}{\zihao{-4}\heiti\bfseries}
\renewcommand{\cftchappagefont}{\zihao{-4}\rmfamily}
\renewcommand{\cftchapleader}{\cftdotfill{\cftdotsep}}
\renewcommand{\cftsecfont}{\zihao{-4}\songti}
\renewcommand{\cftsubsecfont}{\zihao{-4}\songti}
\renewcommand{\cftdotsep}{1.5}
\setlength{\cftbeforechapskip}{4pt}
\setlength{\cftbeforesecskip}{1.5pt}
\setlength{\cftbeforesubsecskip}{1pt}

% 表目录/图目录编号前自动加 “表 ” / “图 ”
\renewcommand{\cfttabpresnum}{表~}
\renewcommand{\cfttabaftersnum}{\hspace{0.5em}}
\setlength{\cfttabnumwidth}{3.8em}
\setlength{\cfttabindent}{0em}
\renewcommand{\cfttabfont}{\zihao{-4}\songti}

\renewcommand{\cftfigpresnum}{图~}
\renewcommand{\cftfigaftersnum}{\hspace{0.5em}}
\setlength{\cftfignumwidth}{3.8em}
\setlength{\cftfigindent}{0em}
\renewcommand{\cftfigfont}{\zihao{-4}\songti}
\tocloftpagestyle{frontplain}

% ---- 定理与命题环境 ----
\newtheoremstyle{scnuprop}
  {8pt}{8pt}{\normalfont}{2\ccwd}{\heiti\bfseries}{：}{0.2em}{}
\theoremstyle{scnuprop}
\newtheorem{proposition}{命题}[chapter]
\newtheorem{remarknote}{性质说明}[chapter]
\newtheorem{theorem}{定理}[chapter]
\newtheorem{definition}{定义}[chapter]

% ---- 列表间距优化 ----
\setlist[itemize]{topsep=3pt, itemsep=2pt, parsep=0pt, leftmargin=2.2\ccwd}
\setlist[enumerate]{topsep=3pt, itemsep=2pt, parsep=0pt, leftmargin=2.2\ccwd}

% ---- 论文元数据存储宏 ----
\newcommand{\scnu@clc}{}
\newcommand{\scnu@udc}{}
\newcommand{\scnu@secret}{公开}
\newcommand{\scnu@studentid}{}
\newcommand{\scnu@degreetype}{专业学位}
\newcommand{\scnu@titlecn}{}
\newcommand{\scnu@titlecnA}{}
\newcommand{\scnu@titlecnB}{}
\newcommand{\scnu@titleen}{}
\newcommand{\scnu@titleenA}{}
\newcommand{\scnu@titleenB}{}
\newcommand{\scnu@titleenC}{}
\newcommand{\scnu@authorcn}{}
\newcommand{\scnu@authoren}{}
\newcommand{\scnu@majorlabel}{专业领域}
\newcommand{\scnu@majorcn}{}
\newcommand{\scnu@majoren}{}
\newcommand{\scnu@directioncn}{}
\newcommand{\scnu@directionen}{}
\newcommand{\scnu@schoolcn}{计算机学院}
\newcommand{\scnu@schoolen}{School of Computer Science}
\newcommand{\scnu@supervisorcn}{}
\newcommand{\scnu@supervisoren}{}
\newcommand{\scnu@datecn}{}
\newcommand{\scnu@dateen}{}
\newcommand{\scnu@defensedate}{}

\newcommand{\scnuclc}[1]{\renewcommand{\scnu@clc}{#1}}
\newcommand{\scnuudc}[1]{\renewcommand{\scnu@udc}{#1}}
\newcommand{\scnusecret}[1]{\renewcommand{\scnu@secret}{#1}}
\newcommand{\scnustudentid}[1]{\renewcommand{\scnu@studentid}{#1}}
\newcommand{\scnudegreetype}[1]{\renewcommand{\scnu@degreetype}{#1}}
\newcommand{\scnutitlecn}[1]{\renewcommand{\scnu@titlecn}{#1}}
\newcommand{\scnutitlecnlines}[2]{\renewcommand{\scnu@titlecnA}{#1}\renewcommand{\scnu@titlecnB}{#2}}
\newcommand{\scnutitleen}[1]{\renewcommand{\scnu@titleen}{#1}}
\newcommand{\scnutitleenlines}[3]{\renewcommand{\scnu@titleenA}{#1}\renewcommand{\scnu@titleenB}{#2}\renewcommand{\scnu@titleenC}{#3}}
\newcommand{\scnuauthorcn}[1]{\renewcommand{\scnu@authorcn}{#1}}
\newcommand{\scnuauthoren}[1]{\renewcommand{\scnu@authoren}{#1}}
\newcommand{\scnumajorlabel}[1]{\renewcommand{\scnu@majorlabel}{#1}}
\newcommand{\scnumajorcn}[1]{\renewcommand{\scnu@majorcn}{#1}}
\newcommand{\scnumajoren}[1]{\renewcommand{\scnu@majoren}{#1}}
\newcommand{\scnudirectioncn}[1]{\renewcommand{\scnu@directioncn}{#1}}
\newcommand{\scnudirectionen}[1]{\renewcommand{\scnu@directionen}{#1}}
\newcommand{\scnuschoolcn}[1]{\renewcommand{\scnu@schoolcn}{#1}}
\newcommand{\scnuschoolen}[1]{\renewcommand{\scnu@schoolen}{#1}}
\newcommand{\scnusupervisorcn}[1]{\renewcommand{\scnu@supervisorcn}{#1}}
\newcommand{\scnusupervisoren}[1]{\renewcommand{\scnu@supervisoren}{#1}}
\newcommand{\scnudatecn}[1]{\renewcommand{\scnu@datecn}{#1}}
\newcommand{\scnudateen}[1]{\renewcommand{\scnu@dateen}{#1}}
\newcommand{\scnudefensedate}[1]{\renewcommand{\scnu@defensedate}{#1}}

% 盲审模式辅助分支命令与自动脱敏
\newcommand{\scnuifblind}[2]{\ifscnu@blind #1\else #2\fi}
\AtBeginDocument{
  \ifscnu@blind
    \renewcommand{\scnu@studentid}{XXXX}
    \renewcommand{\scnu@authorcn}{XXX}
    \renewcommand{\scnu@authoren}{XXX}
    \renewcommand{\scnu@supervisorcn}{XXX}
    \renewcommand{\scnu@supervisoren}{XXX}
    \renewcommand{\scnu@schoolcn}{XXX}
    \renewcommand{\scnu@schoolen}{XXX}
    \hypersetup{
      pdftitle={\scnu@titlecn},
      pdfauthor={},
      pdfsubject={},
      pdfkeywords={},
      pdfcreator={},
      pdfproducer={}
    }
  \else
    \hypersetup{
      pdftitle={\scnu@titlecn},
      pdfauthor={\scnu@authorcn}
    }
  \fi
}

% ---- 页眉页脚样式 ----
% 1. 前置页样式（摘要、目录、表目录、图目录）：无页眉、无页脚线，居中“第 I 页”
\fancypagestyle{frontplain}{
  \fancyhf{}
  \renewcommand{\headrulewidth}{0pt}
  \renewcommand{\footrulewidth}{0pt}
  \fancyfoot[C]{\zihao{5}\songti 第~\thepage~页}
}
\fancypagestyle{plain}{
  \fancyhf{}
  \renewcommand{\headrulewidth}{0pt}
  \renewcommand{\footrulewidth}{0pt}
  \fancyfoot[C]{\zihao{5}\songti 第~\thepage~页}
}

% 2. 正文与参考文献样式：奇偶交替页眉 + 0.4pt 页眉下线 + 0.4pt 页脚上线 + 居中“第 1 页”
\fancypagestyle{mainbody}{
  \fancyhf{}
  \fancyhead[CO]{\zihao{5}\songti \scnu@titlecn}
  \fancyhead[CE]{\zihao{5}\songti \ifscnu@blind 硕士学位论文（匿名送审稿）\else 华南师范大学硕士学位论文\fi}
  \fancyfoot[C]{\zihao{5}\songti 第~\thepage~页}
  \renewcommand{\headrulewidth}{0.4pt}
  \renewcommand{\footrulewidth}{0.4pt}
}

% 3. 致谢/成果首页样式：无页眉、无页脚线，居中“第 N 页”
\fancypagestyle{backplain}{
  \fancyhf{}
  \renewcommand{\headrulewidth}{0pt}
  \renewcommand{\footrulewidth}{0pt}
  \fancyfoot[C]{\zihao{5}\songti 第~\thepage~页}
}

% 双面空白页控制辅助命令（全书双面补位空白偶数页统一隐藏页眉与页码）
\newcommand{\cleardoublepageempty}{%
  \clearpage
  \if@twoside
    \ifodd\c@page\else
      \hbox{}%
      \thispagestyle{empty}%
      \newpage
    \fi
  \fi
}
\renewcommand{\cleardoublepage}{\cleardoublepageempty}
\newcommand{\cleardoublepagefront}{%
  \clearpage
  \if@twoside
    \ifodd\c@page\else
      \hbox{}%
      \thispagestyle{empty}%
      \newpage
    \fi
  \fi
}
\newcommand{\cleardoublepageback}{%
  \clearpage
  \if@twoside
    \ifodd\c@page\else
      \hbox{}%
      \thispagestyle{empty}%
      \newpage
    \fi
  \fi
}

% ==============================================================================
% 封面 1：中文封面
% ==============================================================================
\newcommand{\scnu@coverrow}[2]{%
  {\zihao{4}\heiti\bfseries\makebox[7\ccwd][s]{\xeCJKsetup{CJKglue=\hskip 0pt plus 1filll}#1}：}\hspace{0.5em}%
  \underline{\makebox[6.8cm][c]{\zihao{4}\songti #2}}\\[1.1em]%
}

\newcommand{\makecovercn}{%
  \hypersetup{pageanchor=false}%
  \begin{titlepage}
    \thispagestyle{empty}
    \noindent
    \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll@{}}
      {\zihao{-4}\songti 分类号：\scnu@clc} & {\zihao{-4}\songti 密级：\scnu@secret} \\[0.35em]
      {\zihao{-4}\songti UDC：\scnu@udc}   & {\zihao{-4}\songti 学号：\scnu@studentid} \\
    \end{tabular*}

    \vspace{1.6cm}
    \begin{center}
      \ifscnu@blind
        {\zihao{3}\heiti\bfseries 硕士学位论文（盲审送审本）}\\[1.0cm]
      \else
        \includegraphics[width=8.6cm]{scnuname.pdf}\\[0.25cm]
        {\zihao{4}\bfseries\itshape South China Normal University}\\[1.0cm]
        {\fontsize{30pt}{36pt}\selectfont\heiti\bfseries 硕士学位论文}\\[0.35cm]
      \fi
      {\zihao{3}\heiti\bfseries （\scnu@degreetype）}\\[1.5cm]

      % 带下划线的中文题目（支持 1 行或 2 行）
      \ifx\scnu@titlecnB\@empty
        \underline{\makebox[13.8cm][c]{\zihao{3}\heiti\bfseries \scnu@titlecnA}}\\[1.2cm]
      \else
        \underline{\makebox[13.8cm][c]{\zihao{3}\heiti\bfseries \scnu@titlecnA}}\\[0.75cm]
        \underline{\makebox[13.8cm][c]{\zihao{3}\heiti\bfseries \scnu@titlecnB}}\\[1.0cm]
      \fi

      \vfill
      \begin{minipage}{13.6cm}
        \centering
        \scnu@coverrow{学位申请人}{\scnu@authorcn}
        \scnu@coverrow{\scnu@majorlabel}{\scnu@majorcn}
        \scnu@coverrow{论文研究方向}{\scnu@directioncn}
        \scnu@coverrow{所在学院}{\scnu@schoolcn}
        \scnu@coverrow{导师姓名及职称}{\scnu@supervisorcn}
      \end{minipage}

      \vspace{1.2cm}
      {\zihao{4}\songti \scnu@datecn}
      \vspace{0.3cm}
    \end{center}
  \end{titlepage}
  \cleardoublepageempty
  \hypersetup{pageanchor=true}%
}

% ==============================================================================
% 封面 2：英文扉页
% ==============================================================================
\newcommand{\scnu@encoverrow}[2]{%
  \makebox[4.5cm][l]{\zihao{-4}\bfseries #1}%
  \underline{\makebox[9.5cm][c]{\zihao{-4} #2}}\\[1.1em]%
}

\newcommand{\makecoveren}{%
  \hypersetup{pageanchor=false}%
  \begin{titlepage}
    \thispagestyle{empty}
    \begin{center}
      \vspace*{1.6cm}
      \ifscnu@blind
        {\zihao{3}\bfseries Anonymous Master Dissertation}\\[1.2cm]
      \else
        {\zihao{3}\bfseries South China Normal University}\\[1.2cm]
      \fi
      {\zihao{-3}\bfseries A Dissertation Submitted for the Degree of Master}\\[1.5cm]

      \underline{\makebox[14.2cm][c]{\zihao{3}\bfseries \scnu@titleenA}}\\[0.65cm]
      \ifx\scnu@titleenB\@empty\else
        \underline{\makebox[14.2cm][c]{\zihao{3}\bfseries \scnu@titleenB}}\\[0.65cm]
      \fi
      \ifx\scnu@titleenC\@empty\else
        \underline{\makebox[14.2cm][c]{\zihao{3}\bfseries \scnu@titleenC}}\\[0.65cm]
      \fi

      \vfill
      \begin{minipage}{14.2cm}
        \centering
        \scnu@encoverrow{Supervisor:}{\scnu@supervisoren}
        \scnu@encoverrow{Candidate:}{\scnu@authoren}
        \scnu@encoverrow{Major:}{\scnu@majoren}
        \scnu@encoverrow{Research direction:}{\scnu@directionen}
        \scnu@encoverrow{Department/School:}{\scnu@schoolen}
      \end{minipage}

      \vspace{1.6cm}
      {\zihao{4}\bfseries \scnu@dateen}
      \vspace{0.5cm}
    \end{center}
  \end{titlepage}
  \cleardoublepageempty
  \hypersetup{pageanchor=true}%
}

% ==============================================================================
% 封面 3：华南师范大学学位答辩合格证明（盲审模式下自动隐藏）
% ==============================================================================
\newcommand{\makedefensecert}[1]{%
  \ifscnu@blind\else
  \hypersetup{pageanchor=false}%
  \begin{titlepage}
    \thispagestyle{empty}
    \noindent
    \fboxsep=0pt
    \fboxrule=0.6pt
    \fbox{%
      \begin{minipage}[c][23.2cm][t]{\dimexpr\textwidth-1.2pt\relax}
        \vspace{0.85cm}
        \begin{center}
          {\zihao{3}\heiti\bfseries 华南师范大学学位答辩合格证明}
        \end{center}
        \vspace{0.5cm}
        \hspace*{1.2cm}%
        \begin{minipage}{\dimexpr\textwidth-2.4cm\relax}
          {\zihao{4}\songti\linespread{1.6}\selectfont
          \hspace*{2\ccwd}学位申请人~\scnu@authorcn~向本硕士学位答辩委员会提交题为~\scnu@titlecn~的硕士学位论文，经答辩委员会表决，本学位论文答辩合格，特此证明。}

          \vspace{0.75cm}
          \begin{center}
            {\zihao{-3}\heiti\bfseries 硕士学位论文答辩委员会成员名单}
          \end{center}
          \vspace{0.4cm}

          \begin{center}
            \renewcommand{\arraystretch}{1.45}
            {\zihao{-4}\songti
            \begin{tabular}{|>{\centering\arraybackslash}p{2.1cm}|>{\centering\arraybackslash}p{2.0cm}|>{\centering\arraybackslash}p{4.0cm}|>{\centering\arraybackslash}p{2.0cm}|}
              \hline
              姓名 & 职称 & 单位 & 备注 \\
              \hline
              #1
            \end{tabular}}
          \end{center}

          \vspace{0.85cm}
          {\zihao{4}\songti 指导老师（签名）：\underline{\makebox[4.2cm][c]{}}}

          \vspace{0.85cm}
          \begin{flushright}
            {\zihao{4}\songti 华南师范大学~\scnu@schoolcn（公章）}\\[0.5em]
            {\zihao{4}\songti \scnu@defensedate\hspace{1.8cm}}
          \end{flushright}
        \end{minipage}
      \end{minipage}%
    }
  \end{titlepage}
  \cleardoublepageempty
  \hypersetup{pageanchor=true}%
  \fi
}

% ==============================================================================
% 前置摘要环境
% ==============================================================================
\newenvironment{cnabstract}{%
  \cleardoublepagefront
  \pagestyle{frontplain}
  \thispagestyle{frontplain}
  \pdfbookmark[0]{摘\ 要}{cnabstract}
  \begin{center}
    \vspace*{0pt}
    {\zihao{3}\heiti\bfseries 摘\quad 要}
    \vspace{10pt}
  \end{center}
  \zihao{-4}\normalfont
}{%
  \par
}
\newcommand{\cnkeywords}[1]{%
  \vspace{6pt}
  \noindent{\zihao{-4}\heiti\bfseries 关键词：}{\zihao{-4}\normalfont #1}\par
}

\newenvironment{enabstract}{%
  \cleardoublepagefront
  \pagestyle{frontplain}
  \thispagestyle{frontplain}
  \pdfbookmark[0]{ABSTRACT}{enabstract}
  \begin{center}
    \vspace*{4pt}
    {\zihao{3}\bfseries ABSTRACT}
    \vspace{14pt}
  \end{center}
  \zihao{-4}\rmfamily
}{%
  \par
}
\newcommand{\enkeywords}[1]{%
  \vspace{10pt}
  \noindent{\zihao{-4}\bfseries Keywords: }{\zihao{-4}\rmfamily #1}\par
}

% ==============================================================================
% Frontmatter / Mainmatter / Backmatter 切换命令
% ==============================================================================
\newcommand{\scnufrontmatter}{%
  \frontmatter
  \pagenumbering{Roman}
  \pagestyle{frontplain}
}
\newcommand{\scnumainmatter}{%
  \cleardoublepagefront
  \mainmatter
  \pagenumbering{arabic}
  \pagestyle{mainbody}
}
\newcommand{\scnuappendix}{%
  \appendix
  \ctexset{
    chapter = {
      name = {附录,},
      number = \Alph{chapter},
      aftername = \hspace{0.8em},
    },
  }
  \renewcommand{\thefigure}{\Alph{chapter}.\arabic{figure}}
  \renewcommand{\thetable}{\Alph{chapter}.\arabic{table}}
  \renewcommand{\theequation}{\Alph{chapter}.\arabic{equation}}
}

% 目录、表目录、图目录（各自奇数页起，无页眉，罗马页码）
\newcommand{\scnumaketoc}{%
  \cleardoublepagefront
  \pagestyle{frontplain}
  \thispagestyle{frontplain}
  \tableofcontents
  \cleardoublepagefront
  \pagestyle{frontplain}
  \thispagestyle{frontplain}
  \listoftables
  \cleardoublepagefront
  \pagestyle{frontplain}
  \thispagestyle{frontplain}
  \listoffigures
}

% ==============================================================================
% 后置末页：原创性声明与使用授权声明（盲审模式下自动隐藏）
% ==============================================================================
\newcommand{\makedeclaration}{%
  \ifscnu@blind\else
  \cleardoublepageempty
  \thispagestyle{empty}
  \begin{center}
    \vspace*{0.8cm}
    {\zihao{3}\heiti\bfseries 华南师范大学学位论文原创性声明}
  \end{center}
  \vspace{0.6cm}
  {\zihao{-4}\songti\linespread{1.65}\selectfont
  \hspace*{2\ccwd}本人郑重声明：所呈交的学位论文，是本人在导师的指导下，独立进行研究工作所取得的成果。除文中已经注明引用的内容外，本论文不包含任何其他个人或集体已经发表或撰写过的研究成果。对本文的研究做出重要贡献的个人和集体，均已在文中以明确的方式标明。\par
  \vspace{0.35cm}
  \hspace*{2\ccwd}本人完全意识到本声明的法律结果由本人承担。\par
  \vspace{0.9cm}
  \begin{flushright}
    论文作者签名：\underline{\makebox[3.2cm][c]{}}\hspace{1.2cm}\\[0.7em]
    日期：\hspace{1.5cm}年\hspace{1.0cm}月\hspace{1.0cm}日\hspace{1.2cm}
  \end{flushright}
  }

  \vspace{2.0cm}
  \begin{center}
    {\zihao{3}\heiti\bfseries 学位论文使用授权声明}
  \end{center}
  \vspace{0.6cm}
  {\zihao{-4}\songti\linespread{1.65}\selectfont
  \hspace*{2\ccwd}本论文属于非涉密论文，本人完全了解华南师范大学有关收集、保留、使用学位论文的规定，即研究生在校攻读学位期间论文的知识产权单位属华南师范大学。学校有权保留学位论文并向国家主管部门或其指定机构送交论文的电子版和纸质版，有权将学位论文用于非赢利目的复制并允许论文进入学校图书馆、院系资料室被查阅和借阅，有权将学位论文的内容编入有关数据库进行检索，可以采用复印、缩印或其他方法保存学位论文。\par
  \vspace{1.1cm}
  \noindent
  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll@{}}
    论文作者签名：\underline{\makebox[3.0cm][c]{}} & 导师签名：\underline{\makebox[3.0cm][c]{}} \\[0.8em]
    日期：\hspace{1.2cm}年\hspace{0.8cm}月\hspace{0.8cm}日 & 日期：\hspace{1.2cm}年\hspace{0.8cm}月\hspace{0.8cm}日 \\
  \end{tabular*}\par
  }
  \fi
}

\endinput
