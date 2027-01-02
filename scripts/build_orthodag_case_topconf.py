#!/usr/bin/env python3
"""
Work 2 (OrthoDAG) Top-Conference Multi-Benchmark Case Study Grid
Directly styled after MaAS Figure 6 (4-panel pastel-ribbon grid, dashed outer frames,
3D query/solution cylinders, right-angled orthogonal arrows, verbatim queries)
combined with cute role avatars & side-by-side ARG-Designer clone-collapse contrast!

Covers all 4 adaptive team sizes in ONE dense, publication-ready figure:
  (a) HotpotQA (hotpotqa_105) — 2-agent compact pair vs. 3x Critic clone refusal
  (b) MBPP+ (Mbpp/256)        — 3-agent orthogonal fan-out vs. 4x Alg Designer clone fail
  (c) AQuA-RAT (aqua_236)     — 4-agent orthogonal verify vs. 3x Critic clone wrong (D=66 vs C=46)
  (d) MBPP+ (Mbpp/130)        — 4-agent orthogonal review vs. 5x Bug Fixer total clone fail
"""
from __future__ import annotations

import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, "/Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/scripts")
from topconf_icon_kit import TopConfCanvas, INK, MUTED

OUT_DIR = Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures")
CACHE_DIR = Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/back_up/icons")


def draw_panel(
    cv: TopConfCanvas,
    x: float, y: float, w: float, h: float,
    *,
    ribbon_fill: str,
    ribbon_txt: str,
    case_tag: str,
    query_lines: list[list[tuple[str, str, bool]]],
    off_avatars: list[tuple[str, str, bool]],   # (icon_name, label, is_dup)
    off_badge: str,
    our_root: tuple[str, str],                  # (icon_name, label)
    our_branches: list[tuple[str, str, str]],   # (icon_name, label, fill)
    our_group_label: str,
    our_sol: str,
    our_badge: str,
):
    # Outer dashed MaAS frame
    cv.rect(x, y, w, h, fill="#FFFFFF", stroke="#94A3B8", sw=1.5, rx=12, dashed=True, dash="7,4")

    # ── Top Query Box (MaAS pastel left ribbon + icon + verbatim query) ───────
    qx, qy, qw, qh = x + 12, y + 12, w - 24, 86
    cv.rect(qx, qy, qw, qh, fill="#FFFFFF", stroke=INK, sw=1.4, rx=10)
    cv.left_ribbon(qx + 0.8, qy + 0.8, 102, qh - 1.6, fill=ribbon_fill, rx=9)
    cv.icon("query", qx + 28, qy + 8, 46)
    cv.text(qx + 4, qy + 56, 94, 22, "Query", size=14.0, color=ribbon_txt, bold=True)
    cv.rich_text(qx + 114, qy + 8, qw - 126, qh - 16, query_lines, size=11.8, line_spacing=1.32, align="left")

    # Case tag pill on top-right of query box
    cv.rect(qx + qw - 158, qy + 6, 150, 22, fill=ribbon_fill, stroke="none", rx=6)
    cv.text(qx + qw - 158, qy + 6, 150, 22, case_tag, size=10.5, color=ribbon_txt, bold=True)

    # ── Bottom Workflow Box (MaAS pastel left ribbon + Baseline vs OrthoDAG) ──
    wx, wy, ww, wh = x + 12, qy + qh + 10, w - 24, h - qh - 34
    cv.rect(wx, wy, ww, wh, fill="#FFFFFF", stroke=INK, sw=1.4, rx=10)
    cv.left_ribbon(wx + 0.8, wy + 0.8, 102, wh - 1.6, fill=ribbon_fill, rx=9)
    cv.icon("workflow", wx + 26, wy + wh / 2 - 42, 50)
    cv.text(wx + 4, wy + wh / 2 + 12, 94, 34, "Work-\nflow", size=14.0, color=ribbon_txt, bold=True, line_spacing=1.08)

    # Inner area starts at ix = wx + 112, iw = ww - 122
    ix, iw = wx + 112, ww - 122

    # --- Upper sub-strip: ARG-Designer Clone Collapse (compact red band) ---
    by, bh = wy + 10, 74
    cv.rect(ix, by, iw, bh, fill="#FFF5F5", stroke="#FDA4AF", sw=1.3, rx=8)
    cv.rect(ix + 8, by + 7, 134, 20, fill="#FEE2E2", stroke="#DC2626", sw=1.0, rx=5)
    cv.text(ix + 8, by + 7, 134, 20, "ARG-Designer (AAAI'26)", size=9.8, color="#B91C1C", bold=True)
    cv.rect(ix + iw - 196, by + 7, 188, 20, fill="#DC2626", stroke="none", rx=5)
    cv.text(ix + iw - 196, by + 7, 188, 20, off_badge, size=9.8, color="#FFFFFF", bold=True)

    # Draw baseline avatars evenly spanning the full red strip width
    n_off = len(off_avatars)
    step = (iw - 104) / max(1, n_off - 1) if n_off > 1 else 0
    sx0 = ix + 18
    ay = by + 31
    for i, (ic, lbl, is_dup) in enumerate(off_avatars):
        cx = sx0 + i * step
        if is_dup:
            cv.rect(cx - 3, ay - 2, 74, 38, fill="#FEE2E2", stroke="#DC2626", sw=1.2, rx=7, dashed=True, dash="3,2")
        cv.icon(ic, cx + 1, ay + 1, 30)
        cv.text(cx + 32, ay + 4, 40, 26, lbl, size=9.4, color="#B91C1C" if is_dup else INK, bold=is_dup, align="left")
        if i < n_off - 1:
            cv.poly_arrow([(cx + 74, ay + 16), (cx + step - 6, ay + 16)],
                          color="#DC2626" if is_dup else "#94A3B8", sw=1.6, dashed=is_dup,
                          marker="m_red" if is_dup else "m_gray")

    # --- Lower sub-strip: OrthoDAG (Ours) MaAS-Style Orthogonal Workflow ---
    oy, oh = by + bh + 10, wh - bh - 30
    cv.rect(ix, oy, iw, oh, fill="#F8FFFD", stroke="#6EE7B7", sw=1.4, rx=8)
    cv.rect(ix + 8, oy + 7, 118, 20, fill="#D1FAE5", stroke="#059669", sw=1.0, rx=5)
    cv.text(ix + 8, oy + 7, 118, 20, "ORAD (Ours)", size=10.2, color="#065F46", bold=True)
    cv.rect(ix + iw - 232, oy + 7, 224, 20, fill="#059669", stroke="none", rx=5)
    cv.text(ix + iw - 232, oy + 7, 224, 20, our_badge, size=9.8, color="#FFFFFF", bold=True)

    # MaAS-style pipeline: [3D query] -> [Root Agent] -> (Orthogonal Fan-Out Box) -> [3D solution]
    mid_y = oy + 32 + (oh - 36) / 2
    # 1. Query cylinder
    c1x = ix + 14
    cv.cylinder(c1x, mid_y - 24, 62, 48, "query", fill="#FEF3C7", top_fill="#FDE68A", stroke="#B45309", size=11)

    # 2. Root agent pill
    r_ic, r_lbl = our_root
    r1x = c1x + 86
    cv.poly_arrow([(c1x + 64, mid_y), (r1x - 2, mid_y)], color=INK, sw=1.7, marker="m_ink")
    cv.rect(r1x, mid_y - 26, 116, 52, fill="#FFFBEB", stroke="#D97706", sw=1.6, rx=9)
    cv.icon(r_ic, r1x + 6, mid_y - 19, 38)
    cv.text(r1x + 46, mid_y - 20, 66, 40, r_lbl, size=10.8, color="#92400E", bold=True, align="left")

    # 3. Branches inside MaAS dashed grouping box (hugging stack tightly!)
    nb = len(our_branches)
    bx = r1x + 150
    bw = 198
    max_grp_h = oh - 44
    node_h = 46 if nb == 1 else (44 if nb == 2 else 36)
    node_gap = 8 if nb <= 2 else 6
    total_stack = nb * node_h + (nb - 1) * node_gap
    bh_grp = min(max_grp_h, total_stack + 34)
    by_grp = mid_y - bh_grp / 2 + 2
    cv.rect(bx, by_grp, bw, bh_grp, fill="#FFFFFF", stroke="#64748B", sw=1.2, rx=8, dashed=True, dash="4,3")
    cv.text(bx, by_grp + bh_grp - 17, bw, 15, our_group_label, size=9.8, color="#0F766E", bold=True)

    y_start = by_grp + 8

    bus_left = r1x + 132
    bus_right = bx + bw + 16
    cv.line(r1x + 118, mid_y, bus_left, mid_y, color="#059669", sw=1.8)

    sol_x = bx + bw + 34
    for j, (b_ic, b_lbl, b_fill) in enumerate(our_branches):
        ny = y_start + j * (node_h + node_gap)
        ncy = ny + node_h / 2
        # Orthogonal elbow from root -> branch node
        cv.poly_arrow([(bus_left, mid_y), (bus_left, ncy), (bx + 10, ncy)], color="#059669", sw=1.7, marker="m_green")
        cv.rect(bx + 12, ny, bw - 24, node_h, fill=b_fill, stroke="#059669", sw=1.3, rx=7)
        ic_sz = min(32, node_h - 6)
        cv.icon(b_ic, bx + 18, ncy - ic_sz / 2, ic_sz)
        cv.text(bx + 22 + ic_sz, ny + 1, bw - 42 - ic_sz, node_h - 2, b_lbl, size=10.5, color=INK, bold=True, align="left")
        # Orthogonal merge from branch node -> right bus
        cv.poly_arrow([(bx + bw - 12, ncy), (bus_right, ncy), (bus_right, mid_y)], color="#059669", sw=1.5, head=False)

    # Merge bus -> Solution cylinder
    cv.poly_arrow([(bus_right, mid_y), (sol_x - 2, mid_y)], color="#059669", sw=1.8, marker="m_green")
    cv.cylinder(sol_x, mid_y - 26, 86, 52, our_sol, fill="#D1FAE5", top_fill="#A7F3D0", stroke="#059669", size=11)


def build(lang: str = "zh"):
    W, H = 1680, 980
    cv = TopConfCanvas(W, H, icon_cache_dir=CACHE_DIR, slide_width_in=13.333)
    en = (lang == "en")

    # Academic paper top header bar (just like MaAS Figure 6)
    cv.text(
        30, 14, 1620, 30,
        "ORAD Adaptive Multi-Difficulty Topology Case Studies (HotpotQA · MBPP+ · AQuA-RAT Logged Traces)" if en
        else "ORAD 跨难度自适应拓扑案例对照（HotpotQA · MBPP+ · AQuA-RAT 实测全记录）",
        size=19.5 if en else 20.5, color=INK, bold=True, align="center",
    )
    cv.line(30, 48, W - 30, 48, color=INK, sw=2.0)

    pw, ph = 800, 434
    gap_x, gap_y = 20, 18
    x0, y0 = 30, 64

    # (a) Top-Left: HotpotQA hotpotqa_105 (2-agent compact pair · Soft Blue)
    draw_panel(
        cv, x0, y0, pw, ph,
        ribbon_fill="#DBEAFE", ribbon_txt="#1E3A8A",
        case_tag="HotpotQA · 2-Node" if en else "HotpotQA · 2 人精简",
        query_lines=(
            [
                [("hotpotqa_105  ", "#1D4ED8", True), ("— Multi-hop diplomatic mission & capital QA", INK, False)],
                [("Task: Trace the embassy's home country and capital city location.", "#334155", False)],
                [("Gold Answer: ", MUTED, True), ("Beijing", "#059669", True), ("  (requires concise extraction without over-refusal)", MUTED, False)],
            ] if en else [
                [("hotpotqa_105  ", "#1D4ED8", True), ("— 多跳外交驻地实体问答", INK, False)],
                [("问题：追踪驻外使馆所属国家及其首都驻地位置。", "#334155", False)],
                [("标准答案：", MUTED, True), ("Beijing", "#059669", True), ("  （需简洁抽取，切忌过度质疑拒答）", MUTED, False)],
            ]
        ),
        off_avatars=[("critic", "Critic\n#1", True), ("critic", "Critic\n#2", True), ("critic", "Critic\n#3", True),
                     ("know", "Know", False), ("math", "Math", False)],
        off_badge="✗ Over-Refusal · 3× Critic" if en else "✗ 过度拒答 · 3× Critic 克隆",
        our_root=("math", "Math\nBridge" if en else "Math\n逻辑桥接"),
        our_branches=[("econ", "Economist · Entity" if en else "Economist · 实体抽取", "#ECFDF5")],
        our_group_label="2-Node Orthogonal Pair",
        our_sol="Beijing ✓",
        our_badge="✓ EM=1.0 · 2 Nodes (-60%) · 0 Dup" if en else "✓ EM=1.0 · 2 节点 (-60%) · 零重复",
    )

    # (b) Top-Right: MBPP+ Mbpp/256 (3-agent fan-out · Blush Rose)
    draw_panel(
        cv, x0 + pw + gap_x, y0, pw, ph,
        ribbon_fill="#FFE4E6", ribbon_txt="#9F1239",
        case_tag="MBPP+ · 3-Node" if en else "MBPP+ · 3 人正交",
        query_lines=[
            [("Mbpp/256 · count_Primes_nums(n)", "#BE123C", True)],
            [("Write a python function to count the number of prime", "#334155", False)],
            [("numbers strictly less than a given integer n.  (35× Tests)", "#334155", False)],
        ],
        off_avatars=[("test", "Test", False), ("alg", "Alg\n#1", True), ("alg", "Alg\n#2", True),
                     ("alg", "Alg\n#3", True), ("alg", "Alg\n#4", True)],
        off_badge="✗ 35× Fail · 4× Alg Clones" if en else "✗ 35× 失败 · 4× Alg 克隆",
        our_root=("prog", "Prog*\nSieve" if en else "Prog*\n筛法实现"),
        our_branches=[
            ("pm", "Project Mgr · Spec" if en else "Project Mgr · 结构边界", "#EFF6FF"),
            ("alg", "Alg Designer · O(n)" if en else "Alg Designer · 复杂度", "#F5F3FF"),
        ],
        our_group_label="Orthogonal Review (0 Dup)",
        our_sol="Pass ✓",
        our_badge="✓ All Pass · 3 Nodes (-40%) · 0 Dup" if en else "✓ 全部通过 · 3 节点 (-40%) · 零重复",
    )

    # (c) Bottom-Left: AQuA-RAT aqua_236 (4-agent math verify · Lavender)
    draw_panel(
        cv, x0, y0 + ph + gap_y, pw, ph,
        ribbon_fill="#EDE9FE", ribbon_txt="#5B21B6",
        case_tag="AQuA-RAT · 4-Node" if en else "AQuA-RAT · 4 人验算",
        query_lines=(
            [
                [("aqua_236 (Combinatorics)  ", "#6D28D9", True), ("— 11 candy bars: 3×$0.5, 4×$1, 4×$2.", INK, False)],
                [("How many ways to pick 3 bars with total cost > $4?", "#334155", False)],
                [("Options: ", MUTED, True), ("A) 8  B) 28  ", "#334155", False), ("C) 46 ✓", "#059669", True), ("  D) 66  E) 70", "#334155", False)],
            ] if en else [
                [("aqua_236 (组合计数)  ", "#6D28D9", True), ("— 11 candy bars: 3×$0.5, 4×$1, 4×$2.", INK, False)],
                [("How many ways to pick 3 bars with total cost > $4?", "#334155", False)],
                [("选项：", MUTED, True), ("A) 8  B) 28  ", "#334155", False), ("C) 46 ✓", "#059669", True), ("  D) 66  E) 70", "#334155", False)],
            ]
        ),
        off_avatars=[("critic", "Critic\n#1", True), ("critic", "Critic\n#2", True), ("critic", "Critic\n#3", True),
                     ("know", "Know", False), ("math", "Math", False)],
        off_badge="✗ Wrong D=66 · 3× Critic" if en else "✗ 错选 D=66 · 3× Critic",
        our_root=("critic_calm", "Critic\nBound" if en else "Critic\n边界审计"),
        our_branches=[
            ("prog", "Programmer · Check" if en else "Programmer · 数值验算", "#EFF6FF"),
            ("math", "Math · Casework" if en else "Math · 分类枚举", "#FFF1F2"),
            ("econ", "Economist · Sum" if en else "Economist · 金额核对", "#ECFDF5"),
        ],
        our_group_label="Zero-Dup Cross Verify",
        our_sol="C: 46 ✓",
        our_badge="✓ Correct C=46 · 4 Nodes (-20%)" if en else "✓ 答对 C=46 · 4 节点 (-20%) · 零重复",
    )

    # (d) Bottom-Right: MBPP+ Mbpp/130 (4-agent review · Mint Cyan)
    draw_panel(
        cv, x0 + pw + gap_x, y0 + ph + gap_y, pw, ph,
        ribbon_fill="#CFFAFE", ribbon_txt="#155E75",
        case_tag="MBPP+ · 4-Node" if en else "MBPP+ · 4 人防克隆",
        query_lines=(
            [
                [("Mbpp/130 · max_occurrences(nums)", "#0E7490", True)],
                [("Find the item with maximum frequency in a given list.", "#334155", False)],
                [("Evaluated under EvalPlus 35× edge-case stress tests (ties/empty).", MUTED, False)],
            ] if en else [
                [("Mbpp/130 · max_occurrences(nums)", "#0E7490", True)],
                [("Find the item with maximum frequency in a given list.", "#334155", False)],
                [("需通过 EvalPlus 35× 极端边界压力单测（空值/并列频次）。", MUTED, False)],
            ]
        ),
        off_avatars=[("bug", "Bug\n#1", True), ("bug", "Bug\n#2", True), ("bug", "Bug\n#3", True),
                     ("bug", "Bug\n#4", True), ("bug", "Bug\n#5", True)],
        off_badge="✗ 35× Fail · 5× Bug Clones" if en else "✗ 35× 失败 · 5× Bug 全克隆",
        our_root=("prog", "Prog*\nCore" if en else "Prog*\n核心实现"),
        our_branches=[
            ("bug", "Bug Fixer · Edge" if en else "Bug Fixer · 异常修复", "#EEF2FF"),
            ("alg", "Alg Designer · Hash" if en else "Alg Designer · 哈希优化", "#F5F3FF"),
            ("pm", "Project Mgr · Spec" if en else "Project Mgr · 规范把关", "#F0FDFA"),
        ],
        our_group_label="4-Role Orthogonal DAG",
        our_sol="35× ✓",
        our_badge="✓ 35× Pass · 4 Nodes (-20%) · 0 Dup" if en else "✓ 35× 通过 · 4 节点 (-20%) · 零重复",
    )

    # Subtle bottom note
    cv.text(
        30, H - 24, W - 60, 18,
        "Note: All four traces come verbatim from logged JSON outputs (role sequences, node counts, E=N-1 edges, and verdicts); branch layout illustrates structural contrast." if en
        else "注：四个案例均取自实测 JSON（角色序列、节点数、总边数 E=N−1 及判题结果完全真实；树形分叉为结构对比示意）。",
        size=10.5 if en else 10.8, color=MUTED, align="center",
    )

    if en:
        acl_dir = Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/paper_acl2027/figures")
        ijcai_dir = Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/paper_ijcai27_en/figures")
        svg_p = OUT_DIR / "fig10_case_orad_topconf_en.svg"
        pptx_p = OUT_DIR / "fig10_case_orad_topconf_en.pptx"
        png_p = ijcai_dir / "fig10_case_orad_topconf.png"
        cv.save(svg_p, pptx_p, png_p)
        with Image.open(png_p) as im:
            im.save(png_p, dpi=(300, 300))
            im.save(acl_dir / "fig10_case_orad_topconf.png", dpi=(300, 300))
            im.save(OUT_DIR / "fig10_case_orad_topconf_en.png", dpi=(300, 300))
        print(f"Built Work 2 EN TopConf figure (300 DPI): {png_p} & {acl_dir / 'fig10_case_orad_topconf.png'}")
    else:
        svg_p = OUT_DIR / "fig10_case_orthodag_topconf.svg"
        pptx_p = OUT_DIR / "fig10_case_orthodag_topconf_editable.pptx"
        png_p = OUT_DIR / "fig10_case_orthodag_topconf.png"
        cv.save(svg_p, pptx_p, png_p)
        with Image.open(png_p) as im:
            im.save(png_p, dpi=(300, 300))
        print(f"Built Work 2 ZH TopConf figure (300 DPI): {png_p}")


if __name__ == "__main__":
    build("zh")
    build("en")
