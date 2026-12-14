"""EXP-59: Work-1 (DAGMA-EGRPO) architecture diagram combining:
- 100% of v4_topconf.png's beloved calm muted Morandi palette, continuous sage-teal-to-sand gradient
  top banner, warm ivory paper canvas, and floating white cards with subtle shadows;
- 100% of v5's rigorous, pure-methodology, mathematically complete content (zero experimental numbers,
  all exact FiLM/GATv2/Dual-Projection/DAGMA/Edge-GRPO/Pruning equations, fixed dataflow & order).

Strictly 1 single gpt-image-2.6-sunburst call (2048x1152) anchored directly on v4_topconf.png.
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
V4_STYLE_REF = pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/docs/figures/architecture_diagram_v4_topconf.png")
OUT_DIR = pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/docs/figures")

PROMPT = """Redesign and upgrade the attached academic architecture diagram for a top AI conference paper (ICML / ICLR / ACL) on "DAGMA-EGRPO".

CRITICAL VISUAL STYLE RULE (STRICTLY PRESERVE THE ATTACHED IMAGE'S EXACT COLOR PALETTE & AESTHETIC):
- Keep the EXACT calm, low-saturation Morandi / botanical-paper visual identity of the attached image:
  1. The SINGLE seamless horizontal gradient top header bar transitioning smoothly from muted slate-teal (#6E8F93) → soft sage-olive (#8FA289) → warm muted sand-gold (#C9B68E), divided into 4 columns by thin crisp white vertical hairlines with clean white bold serif column titles.
  2. The soft warm off-white / ivory paper background (#F8F6F0) with generous clean margins and vertical light-gray column dividers.
  3. Crisp pure-white (#FFFFFF) rounded floating cards with subtle soft drop shadows and thin warm-gray borders (#DCD8CC).
  4. Restrained, low-saturation Morandi accents ONLY: dusty slate-blue (#6D8EA0), soft sage green (#84A688), warm sand-ochre (#D6B678), muted terracotta-rose (#C97B70). NEVER use garish neon, bright orange, bright yellow, or harsh saturated boxes!
  5. Keep generous breathing room, refined academic serif/sans typography, and clean thin dark-slate arrows. Replace childish robot faces with sleek, refined minimalist academic node circles/icons in the same muted Morandi tones.

CRITICAL CONTENT & MATHEMATICAL UPGRADE (100% PURE METHODOLOGY — FIX EVERY FLAW IN THE ATTACHED DRAFT):
- REMOVE ALL experimental leaks and fake numbers: NO "-60% Tokens", NO "Top Acc", NO "0 API", NO "0 Token", NO "10 Steps" fake training curve, NO hardcoded "N = 5".
- FIX ALL DATAFLOW & ORDER BUGS:
  - H^(0) and q MUST flow through Zero-Init FiLM → 2-Layer GATv2 → Z, and ONLY Z flows into the Asymmetric Dual-Projection Decoder (W_src, W_dst) — never bypass GATv2!
  - Fix the workflow order at bottom-right so Training (Edge-GRPO) is clearly distinguished from Frozen Inference (Physical Pruning → Execution).
  - Fix formula typos: write u_i^T v_j / √d_h cleanly (NOT u_i^j!).

EXACT 4-COLUMN CONTENT (same 4-column proportion & spacious card rhythm as the attached image):

COLUMN 1 — Top Gradient Title: "Task & Encoding"
- Card 1 ("Task Query Q"): Clean generic task prompt card ("Given task query Q: Analyze, reason, and synthesize a verified solution...").
- Card 2 ("Agent Set V = {v_1, ..., v_N}"): Row of sleek muted Morandi circular agent nodes (v_1, v_2, v_3, ..., v_N) with subtle minimalist role icons and profile descriptors c_i.
- Card 3 ("Sentence Encoder"): Clean encoder block mapping Query Q → task vector q ∈ R^{d_0} and Agent Profiles → feature matrix H^(0) ∈ R^{N × d_0} (drawn as crisp muted Morandi colored 2D/3D vector & grid blocks, with arrows feeding up/right into Card 1 of Column 2).

COLUMN 2 — Top Gradient Title: "Acyclic Topology Design"
- Card 1 ("Task-Conditioned GATv2 + FiLM"):
  - "Zero-Init FiLM": γ(q) = 1 + MLP_FiLM(q),  H̃^(0) = γ(q) ⊙ H^(0) (subtle muted pill: "Identity Start")
  - Arrow → sleek 2-layer multi-head "2-Layer GATv2" block → outputs contextual embeddings Z ∈ R^{N × d_h} (clean arrow straight down into Card 2!).
- Card 2 ("Asymmetric Dual-Projection"):
  - Z splits into two muted blocks: W_src (Sender → u_i) and W_dst (Receiver → v_j)
  - Exact crisp formula: P_{ij} = σ( u_i^T v_j / √d_h + b_{ij} ) · I[i ≠ j]
  - Clean miniature muted-blue asymmetric probability matrix P ∈ [0,1]^{N×N} (diagonal 0, labeled "Asymmetric: P_{ij} ≠ P_{ji}").
- Card 3 ("DAGMA Acyclicity Constraint"):
  - Exact crisp formula in warm ivory box: h_DAGMA(P) = -log det(sI - P ∘ P) + N log s
  - Clean side-by-side 5-node graph comparison (nodes numbered 1, 2, 3, 4, 5 cleanly — no duplicate numbers!):
    Left (muted terracotta tint): "Cyclic (h(P) > 0 ×)" with bidirectional dashed cycles
    Arrow → Right (muted sage tint): "Sparse DAG (h(P) = 0 ✓)" with clean unidirectional acyclic arrows.

COLUMN 3 — Top Gradient Title: "Edge-GRPO Optimization"
- Card 1 ("Same-Query Group Rollout (K DAGs)"):
  - Bernoulli sampling A_{ij}^{(k)} ~ Bernoulli(P_{ij}) producing K miniature candidate DAGs A^(1), A^(2), ..., A^(K)
  - Exact cost-aware reward box: R_k = Acc(ŷ_k, y*) - λ_cost · ||A^(k)||_1 / [N(N-1)]
- Card 2 ("Cost-Aware Edge-GRPO (Critic-Free)"):
  - Clean muted-sage (positive) vs muted-terracotta (negative) miniature bar chart labeled "Edge Marginal Advantage Δ_{ij}" ("Key Causal Edges > 0" vs "Redundant Edges < 0")
  - Exact two crisp stacked formulas below chart:
    Δ_{ij} = ( R̄(A_{ij}=1) - R̄(A_{ij}=0) ) / (σ_R + ε)
    A_{k,ij}^{edge} = (1-α) A_k^{graph} + α · s_{k,ij} Δ_{ij}
- Card 3 ("Joint End-to-End Objective"):
  - Warm sand-tinted crisp formula pill: L_total = L_Edge-GRPO + λ_dagma · h_DAGMA(P)
  - Clean subtle dashed gradient feedback arrow labeled "∇_θ L_total" going left from Card 3 back into Column 2's GATv2 & Dual-Projection (NOT extending into Column 4!).

COLUMN 4 — Top Gradient Title: "Pruning & Execution"
- Card 1 ("Physical Isolated-Node Pruning"):
  - Clean 5-node sparse DAG showing 3 solid muted-colored connected active nodes (top node tagged with warm sand pill "Anchor v_anchor") and 2 faded grey dashed isolated nodes with subtle muted-terracotta skip/prune marker ("Isolated: Skipped")
  - Clean exact set formula: V_active = {v_i | deg_in(v_i) + deg_out(v_i) > 0} ∪ V_anchor
- Card 2 ("Spatio-Temporal Sparse Execution"):
  - Clean active-subgraph multi-round execution diagram: Active Agents V_active exchanging messages via spatial edges E_s and temporal edges E_t across T rounds → "Decision Node v_dec" → muted sage box "Final Answer ŷ ✓"
- Card 3 ("Two-Phase Lifecycle"):
  - Clean two-row numbered horizontal flow (100% logically ordered!):
    Row 1 "Train": 1 Encode → 2 DAGMA Decode → 3 Edge-GRPO
    Row 2 "Infer": 1 Freeze θ → 2 Sample DAG → 3 Physical Prune → 4 Execute

FINAL CHECK:
- Preserve the EXACT serene Morandi sage-teal-to-sand visual harmony, warm ivory canvas, and crisp white cards of the attached reference image.
- Every single formula (γ(q), u_i^T v_j / √d_h, h_DAGMA(P), R_k, Δ_{ij}, A_{k,ij}^{edge}, L_total, V_active) MUST be cleanly typeset and 100% typo-free.
- Every node number (1, 2, 3, 4, 5) MUST be distinct and accurate.
- ZERO experimental percentages, ZERO token/API counts, ZERO fake curves, ZERO Chinese text."""


def load_infistar():
    txt = KEY_FILE.read_text()
    base = re.search(r'OPENAI_BASE_URL="([^"]+)"', txt).group(1).rstrip("/")
    key = re.search(r'OPENAI_API_KEY="([^"]+)"', txt).group(1)
    return base, key


def encode_png_b64(path: pathlib.Path, max_side: int = 1400) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    base, key = load_infistar()
    ref_uri = f"data:image/jpeg;base64,{encode_png_b64(V4_STYLE_REF)}"
    url = f"{base}/images/generations"
    body = {
        "model": "gpt-image-2.6-sunburst",
        "prompt": PROMPT,
        "size": "2048x1152",
        "image": [ref_uri],
    }
    print(f"[EXP-59] Calling gpt-image-2.6-sunburst (2048x1152, anchored on v4_topconf Morandi palette) -> {url}")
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
    out_png = OUT_DIR / "architecture_diagram_v6_morandi.png"
    out_pdf = OUT_DIR / "architecture_diagram_v6_morandi.pdf"
    im.save(out_png, "PNG", dpi=(300, 300))
    im.save(out_pdf, "PDF", resolution=300.0)
    print(f"[EXP-59] SUCCESS! Saved {out_png} ({im.size[0]}x{im.size[1]}) and {out_pdf}")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as e:
        print(f"HTTP Error {e.code}: {e.read().decode('utf-8', errors='replace')[:800]}", file=sys.stderr)
        sys.exit(1)
