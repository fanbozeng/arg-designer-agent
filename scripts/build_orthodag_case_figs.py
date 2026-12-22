#!/usr/bin/env python3
"""
Generate two high-contrast, publication-quality, 100% natively editable PPTX + SVG figures
for Work 2 (OrthoDAG vs. ARG-Designer AAAI'26), using crisp branching/hierarchical tree layouts
so the contrast between redundant duplicate stacks (left) and clean orthogonal fan-out (right)
is unmistakable at a glance!

Note: Role lists, node counts, edge counts (E = N-1), predictions, and pass/fail outcomes are
100% grounded in verified JSON logs; exact parent-pointer layout is clearly labeled as schematic.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/scripts")
from build_case_humaneval50_fig import (
    DualCanvas, W, C_DARK, C_MUTED, C_PANEL, C_BORDER,
    C_GD_HDR, C_GD_HDR_BG, C_GD_ERR, C_GD_ERR_BG, C_GD_ERR_BD,
    C_GD_TEST_BG, C_GD_TEST_BD,
    C_SP_HDR, C_SP_HDR_BG, C_SP_OK, C_SP_OK_BG, C_SP_OK_BD,
    C_SP_ACTIVE_BG, C_SP_ACTIVE_BD, C_SP_ANCHOR_BG, C_SP_ANCHOR_BD,
)

OUT_DIR = Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_rect_node(cv: DualCanvas, cx, cy, w, h, title, sub, *, fill, stroke, txt_color, sub_color=C_MUTED, sw=2.0, dashed=False):
    cv.rect(cx - w / 2, cy - h / 2, w, h, fill=fill, stroke=stroke, sw=sw, rx=10, dashed=dashed)
    cv.text(cx - w / 2 + 6, cy - h / 2 + 6, w - 12, h / 2 - 2, title, size=12.5, color=txt_color, bold=True)
    cv.text(cx - w / 2 + 6, cy + 1, w - 12, h / 2 - 6, sub, size=10.5, color=sub_color, bold=False)


def draw_branching_case(
    *,
    stem: str,
    title: str,
    subtitle: str,
    off_badge: str,
    our_badge: str,
    off_nodes: list[dict],   # {id, cx, cy, w, h, title, sub, dup}
    off_edges: list[tuple[int, int, bool]],  # (src_idx, dst_idx, is_err)
    our_nodes: list[dict],   # {id, cx, cy, w, h, title, sub, fill, stroke, txt}
    our_edges: list[tuple[int, int]],
    off_note_title: str,
    off_note_body: str,
    our_note_title: str,
    our_note_body: str,
    off_out_hdr: str,
    off_out_body: str,
    our_out_hdr: str,
    our_out_body: str,
    mono: bool = False,
):
    h_canvas = 790
    cv = DualCanvas(W, h_canvas)

    # Top Title & Legend
    cv.text(36, 16, 1020, 36, title, size=23, color=C_DARK, bold=True, align="left")
    cv.text(36, 52, 1520, 22, subtitle, size=13.2, color=C_MUTED, align="left")

    leg_x, leg_y = 1045, 20
    cv.rect(leg_x, leg_y, 519, 34, fill=C_PANEL, stroke=C_BORDER, sw=1, rx=8)
    cv.rect(leg_x + 14, leg_y + 9, 16, 16, fill=C_GD_TEST_BG, stroke=C_GD_TEST_BD, sw=1.8, rx=4)
    cv.text(leg_x + 36, leg_y + 4, 132, 26, "同质重复克隆角色", size=12.2, color=C_GD_ERR, align="left")
    cv.rect(leg_x + 178, leg_y + 9, 16, 16, fill=C_SP_ACTIVE_BG, stroke=C_SP_ACTIVE_BD, sw=1.8, rx=4)
    cv.text(leg_x + 200, leg_y + 4, 130, 26, "正交互补专家角色", size=12.2, color=C_DARK, align="left")
    cv.arrow(leg_x + 340, leg_y + 17, leg_x + 370, leg_y + 17, color=C_SP_OK, sw=2.2, marker="arr_green")
    cv.text(leg_x + 376, leg_y + 4, 132, 26, "树形有向信息流", size=12.2, color=C_DARK, align="left")

    # Side-by-side panels
    py, ph = 86, 672
    for x, hdr, badge, hc, hbg, bbg, bbd, bt, pbd in [
        (36, "ARG-Designer (AAAI'26)  —  同质克隆 + 多层冗余回音", off_badge,
         C_GD_HDR, C_GD_HDR_BG, C_GD_ERR_BG, C_GD_ERR_BD, C_GD_ERR, "#CBD5E1"),
        (816, "OrthoDAG (Ours)  —  零重复正交分叉协同树", our_badge,
         C_SP_HDR, C_SP_HDR_BG, C_SP_OK_BG, C_SP_OK_BD, C_SP_OK, "#6EE7B7"),
    ]:
        cv.rect(x, py, 748, ph, fill=C_PANEL, stroke=pbd, sw=1.8, rx=14)
        cv.rect(x + 16, py + 14, 716, 42, fill=hbg, stroke="none", rx=8)
        cv.text(x + 28, py + 16, 692, 38, hdr, size=18.2, color=hc, bold=True, align="left")
        cv.rect(x + 16, py + 64, 716, 32, fill=bbg, stroke=bbd, sw=1.2, rx=7)
        cv.text(x + 28, py + 65, 692, 30, badge, size=13.5, color=bt, bold=True, align="center")

    # Topology cards (tall enough for rich vertical branching!)
    card_y, card_h = py + 108, 286
    cv.rect(52, card_y, 716, card_h, fill="#FFFFFF", stroke="#E2E8F0", sw=1.2, rx=10)
    cv.text(68, card_y + 8, 520, 22, "生成拓扑（E = N−1 树形结构，分叉排布为示意）", size=12.0, color=C_MUTED, bold=True, align="left")

    cv.rect(832, card_y, 716, card_h, fill="#FFFFFF", stroke="#CCFBF1", sw=1.2, rx=10)
    cv.text(848, card_y + 8, 540, 22, "生成拓扑（OrthoMask 严格去重，E = N−1 分叉排布示意）", size=12.0, color=C_SP_HDR, bold=True, align="left")

    # Draw LEFT edges & nodes
    for s_i, t_i, is_err in off_edges:
        s, t = off_nodes[s_i], off_nodes[t_i]
        # Connect smartly from right edge or bottom/top edge
        if abs(t["cx"] - s["cx"]) >= abs(t["cy"] - s["cy"]):
            x1 = s["cx"] + s["w"] / 2 if t["cx"] > s["cx"] else s["cx"] - s["w"] / 2
            y1 = s["cy"]
            x2 = t["cx"] - t["w"] / 2 if t["cx"] > s["cx"] else t["cx"] + t["w"] / 2
            y2 = t["cy"]
        else:
            x1 = s["cx"]
            y1 = s["cy"] + s["h"] / 2 if t["cy"] > s["cy"] else s["cy"] - s["h"] / 2
            x2 = t["cx"]
            y2 = t["cy"] - t["h"] / 2 if t["cy"] > s["cy"] else t["cy"] + t["h"] / 2
        cv.arrow(x1, y1, x2, y2,
                 color=C_GD_ERR if is_err else "#94A3B8",
                 sw=2.3 if is_err else 1.8, dashed=is_err,
                 marker="arr_red" if is_err else "arr_gray")
    for nd in off_nodes:
        draw_rect_node(
            cv, nd["cx"], nd["cy"], nd["w"], nd["h"], nd["title"], nd["sub"],
            fill=C_GD_TEST_BG if nd["dup"] else "#F1F5F9",
            stroke=C_GD_TEST_BD if nd["dup"] else "#64748B",
            txt_color=C_GD_ERR if nd["dup"] else C_DARK,
            sub_color=C_GD_ERR if nd["dup"] else C_MUTED,
            sw=2.2 if nd["dup"] else 1.6,
        )

    # Draw RIGHT edges & nodes (crisp fan-out!)
    for s_i, t_i in our_edges:
        s, t = our_nodes[s_i], our_nodes[t_i]
        x1 = s["cx"] + s["w"] / 2
        y1 = s["cy"]
        x2 = t["cx"] - t["w"] / 2
        y2 = t["cy"]
        cv.arrow(x1, y1, x2, y2, color=C_SP_OK, sw=2.6, dashed=False, marker="arr_green")
    for nd in our_nodes:
        draw_rect_node(
            cv, nd["cx"], nd["cy"], nd["w"], nd["h"], nd["title"], nd["sub"],
            fill=nd["fill"], stroke=nd["stroke"], txt_color=nd["txt"], sw=2.2,
        )

    # Mechanism explanation box
    my, mh = card_y + card_h + 12, 112
    cv.rect(52, my, 716, mh, fill=C_GD_ERR_BG, stroke=C_GD_ERR_BD, sw=1.3, rx=9)
    cv.text(68, my + 9, 684, 24, off_note_title, size=13.8, color=C_GD_ERR, bold=True, align="left")
    cv.text(68, my + 37, 684, 66, off_note_body, size=12.6, color=C_DARK, align="left", line_spacing=1.42)

    cv.rect(832, my, 716, mh, fill=C_SP_OK_BG, stroke=C_SP_OK_BD, sw=1.3, rx=9)
    cv.text(848, my + 9, 684, 24, our_note_title, size=13.8, color=C_SP_OK, bold=True, align="left")
    cv.text(848, my + 37, 684, 66, our_note_body, size=12.6, color=C_DARK, align="left", line_spacing=1.42)

    # Final Outcome card
    oy, oh = my + mh + 12, 126
    cv.rect(52, oy, 716, oh, fill="#FFFFFF", stroke=C_GD_ERR_BD, sw=1.6, rx=10)
    cv.text(68, oy + 9, 684, 24, off_out_hdr, size=13.5, color=C_GD_ERR, bold=True, align="left")
    cv.rect(68, oy + 38, 684, 74, fill=C_GD_ERR_BG, stroke=C_GD_ERR_BD, sw=1, rx=7)
    cv.text(84, oy + 44, 652, 62, off_out_body, size=11.8 if mono else 12.5,
            color=C_DARK, align="left", line_spacing=1.42, mono=mono)

    cv.rect(832, oy, 716, oh, fill="#FFFFFF", stroke=C_SP_OK_BD, sw=1.6, rx=10)
    cv.text(848, oy + 9, 684, 24, our_out_hdr, size=13.5, color=C_SP_OK, bold=True, align="left")
    cv.rect(848, oy + 38, 684, 74, fill=C_SP_OK_BG, stroke=C_SP_OK_BD, sw=1, rx=7)
    cv.text(864, oy + 44, 652, 62, our_out_body, size=11.8 if mono else 12.5,
            color=C_DARK, align="left", line_spacing=1.42, mono=mono)

    # Tiny subtle footnote
    cv.text(36, 764, 1528, 20,
            "注：角色列表、节点数、总边数 (E = N−1) 与判题结果均严格取自实测 JSON；因原始 per_task.json 未存父节点指针，左右分叉布局仅作结构对比示意。",
            size=11.0, color=C_MUTED, align="left")

    svg_p = OUT_DIR / f"{stem}.svg"
    pptx_p = OUT_DIR / f"{stem}_editable.pptx"
    cv.save(svg_p, pptx_p)
    print(f"Saved {svg_p.name} & {pptx_p.name}")


def build_all():
    # 1. AQuA-RAT aqua_236 (4 orthogonal branching roles vs 3x Critic clone cluster!)
    draw_branching_case(
        stem="fig_case_aqua236",
        title="工作二案例对照：AQuA-RAT aqua_236（组合计数）",
        subtitle="题目：11 根巧克力棒（3 根 $0.5、4 根 $1、4 根 $2），任选 3 根总价 > $4 有多少种选法？ · 标准答案：C (46 种)",
        off_badge="✗ 答错（选 D = 66）  |  5 节点 · 冗余度 3/5 (3× Critic 克隆)  |  4 条边",
        our_badge="✓ 答对（选 C = 46）  |  4 节点 · 冗余度 0/4 (零重复 · -20% 人数)  |  3 条边",
        off_nodes=[
            dict(cx=170, cy=card_cy(250), w=150, h=52, title="N0: Critic", sub="重复克隆 #1", dup=True),
            dict(cx=395, cy=card_cy(190), w=150, h=52, title="N1: Critic", sub="重复克隆 #2", dup=True),
            dict(cx=395, cy=card_cy(315), w=150, h=52, title="N2: Critic", sub="重复克隆 #3", dup=True),
            dict(cx=625, cy=card_cy(190), w=162, h=52, title="N3: Know. Expert", sub="通用知识", dup=False),
            dict(cx=625, cy=card_cy(315), w=162, h=52, title="N4: Mathematician", sub="孤立验算", dup=False),
        ],
        off_edges=[(0, 1, True), (0, 2, True), (1, 3, False), (2, 4, False)],
        our_nodes=[
            dict(cx=985, cy=card_cy(252), w=186, h=64, title="N0: Mathematician", sub="主控 · 组合分类枚举",
                 fill=C_SP_ANCHOR_BG, stroke=C_SP_ANCHOR_BD, txt="#92400E"),
            dict(cx=1345, cy=card_cy(156), w=210, h=54, title="N1: Critic", sub="边界核查（严格 > $4）",
                 fill="#FEE2E2", stroke="#EF4444", txt="#991B1B"),
            dict(cx=1345, cy=card_cy(252), w=210, h=54, title="N2: Programmer", sub="代码枚举交叉验算",
                 fill=C_SP_ACTIVE_BG, stroke=C_SP_ACTIVE_BD, txt="#1E40AF"),
            dict(cx=1345, cy=card_cy(348), w=210, h=54, title="N3: Economist", sub="金额与单价组合核对",
                 fill=C_SP_OK_BG, stroke=C_SP_OK_BD, txt="#065F46"),
        ],
        our_edges=[(0, 1), (0, 2), (0, 3)],
        off_note_title="为什么出错：3 个同质 Critic 克隆抢占多条分支",
        off_note_body="原生 ARG-Designer 没有硬正交掩码，在 5 节点中生出 3 个 Critic 克隆占据\n前两层关键位置，同质质疑互相放大，挤压了验算与核对分工，最终重复计数出错。",
        our_note_title="为什么答对：1 主控 + 3 异构专才放射状分工",
        our_note_body="OrthoDAG 强制 4 个槽位各司其职：Mathematician 主导分类枚举，并行分发给\nCritic（查边界）、Programmer（数值验算）、Economist（核金额），零冗余一次算准。",
        off_out_hdr="最终输出对比（ARG-Designer） → 预测 D (66)  ·  ✗ 错误（高估 +20 种）",
        off_out_body="标准选项：A) 8   B) 28   C) 46   D) 66   E) 70\nARG-Designer 预测：D (66)  ✗   —  因重复计数未能正确排除总价 ≤ $4 的组合",
        our_out_hdr="最终输出对比（OrthoDAG） → 预测 C (46)  ·  ✓ 精确命中",
        our_out_body="精确分类枚举：(2,2,2) → C(4,3) = 4  |  (2,2,1) → C(4,2)·C(4,1) = 24\n              (2,2,0.5) → C(4,2)·C(3,1) = 18   合计 = 4 + 24 + 18 = 46 (C)  ✓",
        mono=False,
    )

    # 2. MBPP+ Mbpp/256 (3 orthogonal branching roles vs 4x Algorithm Designer clone!)
    draw_branching_case(
        stem="fig_case_mbpp256",
        title="工作二案例对照：MBPP+ Mbpp/256 (count_Primes_nums)",
        subtitle="题目：实现函数 count_Primes_nums(n)，返回严格小于 n 的质数个数（需通过 EvalPlus 80× 压力单测）",
        off_badge="✗ 测试失败  |  5 节点 · 冗余度 4/5 (4× Alg 克隆)  |  4 条边",
        our_badge="✓ 全部通过  |  3 节点 · 冗余度 0/3 (零重复 · -40% 人数)  |  2 条边",
        off_nodes=[
            dict(cx=165, cy=card_cy(252), w=150, h=54, title="N0: Test Analyst", sub="孤立测试输入", dup=False),
            dict(cx=395, cy=card_cy(190), w=152, h=52, title="N1: Alg Designer", sub="重复克隆 #1", dup=True),
            dict(cx=395, cy=card_cy(315), w=152, h=52, title="N2: Alg Designer", sub="重复克隆 #2", dup=True),
            dict(cx=625, cy=card_cy(190), w=152, h=52, title="N3: Alg Designer", sub="重复克隆 #3", dup=True),
            dict(cx=625, cy=card_cy(315), w=152, h=52, title="N4: Alg Designer", sub="重复克隆 #4", dup=True),
        ],
        off_edges=[(0, 1, False), (0, 2, False), (1, 3, True), (2, 4, True)],
        our_nodes=[
            dict(cx=1005, cy=card_cy(252), w=210, h=64, title="N0: Programming Expert", sub="主控 · 埃氏筛核心实现",
                 fill=C_SP_ANCHOR_BG, stroke=C_SP_ANCHOR_BD, txt="#92400E"),
            dict(cx=1360, cy=card_cy(192), w=210, h=58, title="N1: Project Manager", sub="结构规范与边界把关",
                 fill=C_SP_ACTIVE_BG, stroke=C_SP_ACTIVE_BD, txt="#1E40AF"),
            dict(cx=1360, cy=card_cy(314), w=210, h=58, title="N2: Algorithm Designer", sub="时间复杂度与筛法核验",
                 fill=C_SP_OK_BG, stroke=C_SP_OK_BD, txt="#065F46"),
        ],
        our_edges=[(0, 1), (0, 2)],
        off_note_title="为什么出错：4 个同质 Algorithm Designer 克隆坍缩",
        off_note_body="原生 ARG-Designer 将 5 节点中的 4 个全部退化为 Algorithm Designer 克隆，\n双层分支全部在重复同一种算法视角，缺失工程实现与结构把关，未能通过严格单测。",
        our_note_title="为什么通过：1 实现主控 + 2 正交审核（人数 -40%）",
        our_note_body="OrthoDAG 彻底剔除重复槽位，仅用 3 名互补专家：Programming Expert 实现代码，\n并行交给 Project Manager（规范/边界）与 Algorithm Designer（筛法优化）收口。",
        off_out_hdr="评测结果（ARG-Designer · 5 节点 / 4 边） → ✗ EvalPlus 严格单测失败",
        off_out_body="Roles: [Test Analyst, 4× Algorithm Designer]  (冗余度 4/5!)\nStatus: Failed  ✗   |   Nodes: 5   Edges: 4",
        our_out_hdr="评测结果（OrthoDAG · 3 节点 / 2 边） → ✓ EvalPlus 严格单测通过",
        our_out_body="Roles: [Programming Expert, Project Manager, Algorithm Designer]  (冗余度 0/3!)\nStatus: Passed  ✓   |   Tokens: 18,491   |   Nodes: 3 (-40%)   Edges: 2 (-50%)",
        mono=True,
    )


def card_cy(y: float) -> float:
    """Shift helper from card-centered logical coords to absolute canvas Y (card_y=194, card_h=286)."""
    return y + 98


if __name__ == "__main__":
    build_all()
