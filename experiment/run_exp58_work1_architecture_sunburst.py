"""EXP-58: Pure-methodology 2K top-conference architecture diagram for Work-1 (DAGMA-EGRPO)
using cached FigureForge Stage-1 visual grammar + 4 real top-venue references + gpt-image-2.6-sunburst.
Strictly 1 single API call. Saves to GDesigner/docs/figures/architecture_diagram_v5_sunburst.{png,pdf}.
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
SCRATCH = pathlib.Path("/Users/caobenhui/.gemini/antigravity/brain/f63a9e61-fb2e-4000-aeac-13374e3173d6/scratch")
OUT_DIR = pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/docs/figures")

REF_IMAGES = [
    ("TopoDIM (ACL 2026)", SCRATCH / "ref_archs/crop_topodim_fig2.jpg"),
    ("GoAgent (2026)", SCRATCH / "ref_archs/crop_goagent_fig2.jpg"),
    ("Retrv-R1 (NeurIPS 2025)", pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/topconf-paper-figure-gallery/images/neurips/final/neurips2025-1279.jpg")),
    ("LLM-MAS Graph Gen (ACL 2025)", pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/topconf-paper-figure-gallery/images/acl/final/acl2025-2025.findings-acl.78.jpg")),
]

WORK1_CONTENT = """Framework Name: DAGMA-EGRPO: Sparse Acyclic Communication Topology Optimization for Multi-Agent Collaboration

CRITICAL PURITY CONSTRAINT:
- This is a PURE METHODOLOGY ARCHITECTURE FIGURE (Figure 1 / Figure 2 in a top AI conference paper — ICML / ICLR / ACL).
- Do NOT include ANY dataset names, benchmark scores, percentage gains (NO "-60% Tokens", NO "Top Acc"), API counts ("NO 0 API"), latencies, step counts ("NO 10 Steps"), or fake training-dynamics line plots.
- Every element must strictly represent general methodology, mathematical equations, graph topology transformations, and clean data/gradient flow.

Structure the figure cleanly into 4 richly populated vertical columns on a pure white 16:9 canvas (matching the crisp top-conference aesthetic of TopoDIM ACL'26, GoAgent, Retrv-R1 NeurIPS'25, and ACL'25 MAS Graph Gen — cohesive pastel column headers, dashed internal sub-frames, typeset LaTeX equations, 3D colored embedding/matrix blocks, clean vector DAG visuals, and minimalist academic icons — NO childish cartoon robots):

COLUMN 1 — Header: "1. Task-Conditioned Encoding"
- Top block "Task Query Q": generic clean prompt card ("Given task query Q: Analyze, reason, and synthesize a verified solution...")
- Middle block "Heterogeneous Agent Set V = {v_1, ..., v_N}": 5 sleek minimalist academic node icons labeled v_1, v_2, v_3, ..., v_N with role descriptions c_i
- "Sentence Encoder" producing crisp 3D colored tensors: task vector q ∈ R^{d_0} and initial agent feature matrix H^(0) ∈ R^{N × d_0}
- Bottom dashed sub-box "Zero-Init FiLM + 2-Layer GATv2":
  - Clean modulation equation: γ(q) = 1 + MLP_FiLM(q),  H̃^(0) = γ(q) ⊙ H^(0) (small badge: "Zero-Init Identity Start")
  - Sleek 2-layer stacked multi-head graph attention block ("2-Layer GATv2") outputting contextual node embeddings Z ∈ R^{N × d_h} (clean arrow from Z directly into Column 2!)

COLUMN 2 — Header: "2. Asymmetric Acyclic Decoding"
- Top dashed sub-box "Asymmetric Dual-Projection Decoder" (receiving Z from Column 1):
  - Splits Z through two learnable projection blocks: "W_src (Sender) → u_i" and "W_dst (Receiver) → v_j"
  - Exact equation: P_{ij} = σ( u_i^T v_j / √d_h + b_{ij} ) · I[i ≠ j]
  - Clean miniature N×N asymmetric probability matrix heatmap P ∈ [0,1]^{N×N} with zero diagonal and label "Asymmetric: P_{ij} ≠ P_{ji}"
- Bottom dashed sub-box "DAGMA Continuous Acyclicity Constraint":
  - Exact log-det equation box: h_DAGMA(P) = -log det(sI - P ∘ P) + N log s
  - Crisp side-by-side topology transformation:
    Left (red-tinted): "Cyclic Echo-Chamber (h(P) > 0 ×)" with bidirectional dashed/red cycles among nodes 1..5
    Arrow → Right (green-tinted): "Sparse Causal DAG (h(P) = 0 ✓)" with clean unidirectional acyclic edges among nodes 1..5

COLUMN 3 — Header: "3. Cost-Aware Edge-GRPO"
- Top sub-box "Same-Query Group Rollout (K Graphs)":
  - Bernoulli sampling from P into K candidate DAGs: miniature graphs A^(1), A^(2), ..., A^(K)
  - Clean cost-aware reward equation:
    R_k = Acc(ŷ_k, y*) - λ_cost · ||A^(k)||_1 / [N(N-1)]
- Middle coral-tinted highlight box "Edge-Level Credit Assignment (Critic-Free)":
  - Clean conceptual bar schematic of edge marginal advantages Δ_{ij}: green positive bars ("Key Causal Edges: Δ_{ij} > 0") vs coral negative bars ("Redundant Edges: Δ_{ij} < 0")
  - Exact mathematical definitions:
    Δ_{ij} = ( R̄(A_{ij}=1) - R̄(A_{ij}=0) ) / (σ_R + ε)
    A_{k,ij}^edge = (1-α) A_k^graph + α · s_{k,ij} Δ_{ij}
- Bottom sub-box "Joint Policy & Acyclicity Objective":
  - Clean boxed equation: L_total = L_Edge-GRPO + λ_dagma · h_DAGMA(P)
  - Subtle dashed gradient feedback arrow labeled "∇_θ L_total" pointing back toward Column 1–2 learnable parameters

COLUMN 4 — Header: "4. Physical Pruning & Execution"
- Top dashed sub-box "Isolated-Node Physical Pruning & Anchor":
  - Crisp 5-node graph: 3 solid colored connected active nodes (one badged "Anchor v_anchor") vs 2 faded grey dashed isolated nodes with scissor/skip icon labeled "Isolated: Skipped"
  - Exact active set equation: V_active = {v_i | deg_in(v_i) + deg_out(v_i) > 0} ∪ V_anchor
- Middle sub-box "Spatio-Temporal Multi-Round Execution":
  - Clean multi-round execution diagram: Active subgraph V_active exchanging messages via spatial edges E_s (within round) & temporal edges E_t (across rounds t = 1 ... T) → "Decision Node v_dec" → "Final Answer ŷ ✓"
- Bottom compact workflow card "Two-Phase Lifecycle":
  - Row 1 (Train): "Encode → Asymmetric Decode (DAGMA) → Edge-GRPO Update"
  - Row 2 (Infer): "Freeze θ → Sample Sparse DAG → Physical Prune → Execute"
"""


def load_infistar():
    txt = KEY_FILE.read_text()
    base = re.search(r'OPENAI_BASE_URL="([^"]+)"', txt).group(1).rstrip("/")
    key = re.search(r'OPENAI_API_KEY="([^"]+)"', txt).group(1)
    return base, key


def encode_jpeg_b64(path: pathlib.Path, max_side: int = 1200) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    base, key = load_infistar()
    grammar = json.loads((SCRATCH / "figureforge_stage1_grammar.json").read_text())
    ref_b64s = [encode_jpeg_b64(p) for _, p in REF_IMAGES]
    ref_uris = [f"data:image/jpeg;base64,{b64}" for b64 in ref_b64s]

    style_summary = json.dumps({
        "palette": grammar.get("palette"),
        "layout": grammar.get("layout"),
        "density": grammar.get("density"),
        "styleFingerprint": grammar.get("styleFingerprint"),
        "elements": grammar.get("elements"),
        "hierarchy": grammar.get("hierarchy"),
        "refinedStyleGuide": grammar.get("refinedStyleGuide"),
    }, ensure_ascii=False)

    prompt = f"""Create a publication-grade 16:9 top-conference (ICML / ICLR / ACL) framework overview figure for an AI research paper.

COMPOSITION RULES (MANDATORY):
- Fill the complete 16:9 rectangular white canvas with 4 balanced vertical columns and small even margins/gutters. No missing corner, no L-shaped content, no large empty blank region.
- Synthesize the shared top-conference visual grammar of the attached 4 reference figures (TopoDIM ACL'26, GoAgent 2026, Retrv-R1 NeurIPS'25, ACL'25 MAS Graph Gen): crisp thin solid/dashed rounded frames, subtle cohesive pastel tinted column headers and nested sub-blocks, cleanly typeset LaTeX-style equations, colored 3D embedding/matrix blocks, crisp DAG diagrams, and minimalist academic vector icons.
- Do NOT copy any content, datasets, animals, or words from the reference figures — ONLY inherit their rich academic layout density, visual elegance, border hierarchy, and publication polish.
- NEVER draw planning metadata, pixel coordinates, zone codes, benchmark numbers, experimental percentages, timings, or fake training curves.
- ALL visible text must be crisp, short, accurately spelled English + standard math notation. Zero Chinese characters, zero gibberish, zero overlapping text.

SHARED VISUAL GRAMMAR CONTRACT:
{style_summary}

PAPER-SPECIFIC CONTENT TO DRAW (PURE METHODOLOGY ONLY):
{WORK1_CONTENT}

FINAL CHECK: Read the figure as an ICML/ACL reviewer. Ensure exact mathematical notation (check u_i^T v_j / √d_h, h_DAGMA(P) = -log det(sI - P ∘ P) + N log s, Δ_ij, A_{{k,ij}}^edge, V_active), clean logical flow Z -> W_src/W_dst -> P -> Edge-GRPO & Physical Pruning, ZERO experimental numbers/timings, and cohesive minimalist styling."""

    url = f"{base}/images/generations"
    body = {
        "model": "gpt-image-2.6-sunburst",
        "prompt": prompt,
        "size": "2048x1152",
        "image": ref_uris,
    }
    print(f"[EXP-58] Calling gpt-image-2.6-sunburst (2048x1152, 4 top-venue refs) -> {url}")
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
    out_png = OUT_DIR / "architecture_diagram_v5_sunburst.png"
    out_pdf = OUT_DIR / "architecture_diagram_v5_sunburst.pdf"
    im.save(out_png, "PNG", dpi=(300, 300))
    im.save(out_pdf, "PDF", resolution=300.0)
    print(f"[EXP-58] SUCCESS! Saved {out_png} ({im.size[0]}x{im.size[1]}) and {out_pdf}")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as e:
        print(f"HTTP Error {e.code}: {e.read().decode('utf-8', errors='replace')[:800]}", file=sys.stderr)
        sys.exit(1)
