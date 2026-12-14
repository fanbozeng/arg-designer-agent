"""EXP-60: Work-2 (DAG-DPO-ARG) pure-methodology 2K architecture diagram in the EXACT same
calm muted Morandi gradient-banner style as Work-1's architecture_diagram_v6_morandi.png,
so Chapter 3 (Work-1) and Chapter 4 (Work-2) form a 100% visually unified thesis figure pair!

Strictly 1 single gpt-image-2.6-sunburst call (2048x1152) anchored directly on v6_morandi.png.
"""
import base64
import json
import pathlib
import re
import sys
import urllib.error
import urllib.request
from io import BytesIO
from PIL import Image

KEY_FILE = pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/生图.tex")
STYLE_REF = pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/docs/figures/architecture_diagram_v6_morandi.png")
OUT_DIR = pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures")

PROMPT = """Create a companion academic architecture diagram for a top AI conference paper (ICML / ICLR / ACL) on "DAG-DPO-ARG: Structure-Aware & Gradient-Balanced Autoregressive Multi-Agent Topology Generation" that is the EXACT visual sister figure to the attached reference diagram.

CRITICAL VISUAL STYLE RULE (100% MATCH THE ATTACHED REFERENCE DIAGRAM'S EXACT PALETTE & LAYOUT):
- Copy ONLY the visual aesthetic, color palette, typography, and card rhythm of the attached image — NEVER copy any Work-1 formulas or labels (NO GATv2, NO FiLM, NO DAGMA, NO Edge-GRPO!).
- Keep the EXACT calm, low-saturation Morandi / botanical-paper visual identity:
  1. The SINGLE seamless horizontal gradient top header bar transitioning smoothly from muted slate-teal (#6E8F93) → soft sage-olive (#8FA289) → warm muted sand-gold (#C9B68E), divided into 4 columns by thin crisp white vertical hairlines with clean white bold serif column titles.
  2. The soft warm off-white / ivory paper background (#F8F6F0) with generous clean margins and thin light-gray vertical column dividers.
  3. Crisp pure-white (#FFFFFF) rounded floating cards with subtle soft drop shadows and thin warm-gray borders (#DCD8CC).
  4. Restrained low-saturation Morandi accents ONLY: dusty slate-blue (#6D8EA0), soft sage green (#84A688), warm sand-ochre (#D6B678), muted terracotta-rose (#C97B70). Zero garish bright saturated colors, zero cartoonish robots.
  5. Clean academic serif/sans typography, crisp dark-slate arrows, generous breathing room, and sleek minimalist vector icons.

CRITICAL CONTENT RULE (100% PURE METHODOLOGY FOR WORK-2 DAG-DPO-ARG — ZERO EXPERIMENTAL NUMBERS):
- ZERO dataset names (NO Mbpp, NO HumanEval, NO MMLU, NO HotpotQA, NO AQuA).
- ZERO timings, parameter counts, token counts, percentages, epoch counts, or fake result charts.
- Every single symbol and equation MUST be 100% typo-free!

EXACT 4-COLUMN CONTENT (same 4-column proportion & spacious floating-card rhythm as the attached reference):

COLUMN 1 — Top Gradient Title: "Inputs & Preference Pool"
- Card 1 ("Task Query Q & Role Pool R"):
  - Clean generic prompt snippet ("Given task query Q: Decompose, reason, verify, and synthesize solution...")
  - Row of 4 sleek muted Morandi circular role nodes labeled r_1, r_2, r_3, ..., r_{|R|} with minimalist icons (code, math, plan, verify)
  - Compact "Sentence Encoder" producing muted Morandi colored vector/matrix blocks: q ∈ R^d and E_R ∈ R^{|R| × d} (clean arrows flowing right into Column 2).
- Card 2 ("Same-Query Preference Pool (M3a)"):
  - 3 subtle muted pills: "Base Templates" | "Semantic Anchor" | "Multi-Temp Rollout"
  - Clean warm-ivory formula box: U(G, Q) = Score(G, Q) - λ_cost · Cost(G)
  - Side-by-side miniature DAG comparison:
    Left (muted sage check ✓): "Winner G+" (3 distinct-color orthogonal nodes)
    ">"
    Right (muted terracotta cross ×): "Loser G-" (3 identical-color duplicate nodes)
  - Subtle bottom tag: "Dual-Track Pairs: w_main (Accuracy), w_aux (Efficiency)"

COLUMN 2 — Top Gradient Title: "StructDec Prefix Decoder"
- Card 1 ("F-DAGNN: Topological Prefix Encoder"):
  - Miniature Prefix DAG G_<i (nodes v_1 → v_2, v_3 with directed edges α_{1→2}, α_{1→3})
  - Clean exact equation: h_t^{dag} = GRUCell(e_{r_t}, Σ_{u∈N^-(v_t)} α_{u→t} h_u^{dag}) → Readout h_{dag}^{(i)}
- Card 2 ("OrthoCov: Gram-Schmidt Residual"):
  - Crisp 3D geometric subspace projection diagram in muted Morandi colors: task vector q projected onto orthonormal selected-role plane span(Q_<i) with basis u_1, highlighting a muted terracotta perpendicular arrow r_{uncov}^{(i)}
  - Clean stacked exact formulas beside diagram:
    r_{uncov}^{(i)} = q - Σ_k (u_k^T q) u_k
    γ_{cov}^{(i)} = 1 - ||r_{uncov}^{(i)}|| / ||q||
- Card 3 ("Autoregressive Role & Edge Decoding"):
  - Role-agnostic O(1) scoring formula: l_i(r) = z_i^T e_r / √d
  - Horizontal muted bar chart "Orthogonal Mask (M3b: -∞ on V_<i)": r_1 (terracotta ×), r_2 (terracotta ×), r_3 (sage green bar ✓), r_4, ..., STOP
  - Miniature step transition: G_<i → "e_{j→i} ?" → G_i (subtle loop label "Until STOP").

COLUMN 3 — Top Gradient Title: "Cost-Aware Graph-DPO"
- Card 1 ("Two-Stage Offline Alignment"):
  - Stage 1 muted slate pill: "Stage 1: SFT Warm-Start (G+)" → arrow → "Frozen Reference π_ref" (subtle lock/snowflake icon)
  - Stage 2 muted sage pill: "Stage 2: Dual-Track DPOP-cDPO" aligning π_θ vs π_ref on (Q, G+, G-, w)
  - Clean boxed equation:
    L_DPO = -w [ (1 - ε) log σ(δ_θ) + ε log σ(-δ_θ) + α_mle log π_θ(G+ | Q) ]
- Card 2 ("50-50 Node/Edge Gradient Balance"):
  - Warm ivory formula box: log π_θ(G | Q) = 0.5 L_node + 0.5 L_edge
  - Clean conceptual paired bars in muted Morandi tones:
    "Unbalanced (α ≪ 0.5)": short Node bar vs long terracotta Edge bar ("Edge Dominance")
    "Balanced (α = 0.5)": equal-length slate Node & sage Edge bars ("Stable STOP")
- Card 3 ("Graph Likelihood Decomposition"):
  - Two clean stacked exact equations:
    L_node = - Σ_{i=1}^{n+1} log π_θ(r_i | G_<i, Q)
    L_edge = - Σ_{(u,v)∈E} log π_θ(e_{u→v} | G_<v, Q)
  - Subtle dashed gradient feedback arrow labeled "∇_θ L_DPO" pointing cleanly left from Column 3 back into Column 2's StructDec (NOT extending into Column 4!).

COLUMN 4 — Top Gradient Title: "Orthogonal Execution"
- Card 1 ("Autoregressive Zero-Duplicate DAG"):
  - Crisp 4-node orthogonal communication DAG with distinct muted Morandi colors (v_1 → {v_2, v_3, v_4} → "Decision Node v_dec" → muted sage box "Final Answer ŷ ✓")
  - Subtle contrast pill underneath: "Distinct Complementary Roles (0 Duplicates ✓)"
- Card 2 ("K-Round Message Passing"):
  - Clean conceptual message-flow diagram showing active distinct agents exchanging complementary analyses across K rounds with muted colored state vectors h_u^(t), h_v^(t) → Aggregator
- Card 3 ("Two-Phase Lifecycle"):
  - Clean two-row numbered horizontal flow (exact visual match to the reference diagram's bottom-right card!):
    Row 1 "Train": 1 Preference Pool → 2 SFT (π_ref) → 3 Balanced Graph-DPO
    Row 2 "Infer": 1 Freeze π_θ → 2 StructDec + Mask → 3 Orthogonal DAG → 4 Execute

FINAL CHECK:
- 100% EXACT Morandi sage-teal-to-sand visual harmony matching the attached reference image.
- 100% Work-2 DAG-DPO-ARG content ONLY (ZERO Work-1 terms like GATv2/FiLM/DAGMA/Edge-GRPO!).
- Every single word and math symbol (λ_cost, Cost(G), r_{uncov}^{(i)}, γ_{cov}^{(i)}, z_i^T e_r / √d, L_DPO, 0.5 L_node + 0.5 L_edge, L_node, L_edge) MUST be 100% accurately spelled.
- ZERO experimental numbers, ZERO dataset names, ZERO Chinese text."""


def load_infistar():
    txt = KEY_FILE.read_text()
    base = re.search(r'OPENAI_BASE_URL="([^"]+)"', txt).group(1).rstrip("/")
    key = re.search(r'OPENAI_API_KEY="([^"]+)"', txt).group(1)
    return base, key


def encode_b64(path: pathlib.Path, max_side: int = 1400) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    base, key = load_infistar()
    ref_uri = f"data:image/jpeg;base64,{encode_b64(STYLE_REF)}"
    url = f"{base}/images/generations"
    body = {
        "model": "gpt-image-2.6-sunburst",
        "prompt": PROMPT,
        "size": "2048x1152",
        "image": [ref_uri],
    }
    print(f"[EXP-60] Calling gpt-image-2.6-sunburst (2048x1152, matched Morandi sister style) -> {url}")
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    item = (data.get("data") or [{}])[0]
    if item.get("b64_json"):
        raw_bytes = base64.b64decode(item["b64_json"])
    elif item.get("url"):
        with urllib.request.urlopen(item["url"], timeout=120) as r_img:
            raw_bytes = r_img.read()
    else:
        raise RuntimeError(f"Unexpected response: {str(data)[:500]}")

    im = Image.open(BytesIO(raw_bytes)).convert("RGB")
    out_png = OUT_DIR / "fig_framework_architecture_morandi.png"
    out_pdf = OUT_DIR / "fig_framework_architecture_morandi.pdf"
    im.save(out_png, "PNG", dpi=(300, 300))
    im.save(out_pdf, "PDF", resolution=300.0)
    print(f"[EXP-60] SUCCESS! Saved {out_png} ({im.size[0]}x{im.size[1]}) and {out_pdf}")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as e:
        print(f"HTTP Error {e.code}: {e.read().decode('utf-8', errors='replace')[:800]}", file=sys.stderr)
        sys.exit(1)
