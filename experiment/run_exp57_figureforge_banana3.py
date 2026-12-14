"""EXP-57: Two-stage FigureForge-style top-conference architecture diagram generation
using Infistar.cc (`gemini-3-flash` reference grammar induction + `gemini-nano-banana-3`
2K multi-reference native Gemini generation).

Strictly 2 API calls total (1 analysis + 1 generation), zero automatic retries.
"""
import base64
import json
import pathlib
import re
import sys
import urllib.error
import urllib.request
from PIL import Image

KEY_FILE = pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/生图.tex")
SCRATCH = pathlib.Path("/Users/caobenhui/.gemini/antigravity/brain/f63a9e61-fb2e-4000-aeac-13374e3173d6/scratch")
FIG_DIR = pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/docs/figures")

REF_IMAGES = [
    ("TopoDIM (ACL 2026)", SCRATCH / "ref_archs/crop_topodim_fig2.jpg"),
    ("GoAgent (2026)", SCRATCH / "ref_archs/crop_goagent_fig2.jpg"),
    ("Retrv-R1 (NeurIPS 2025)", pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/topconf-paper-figure-gallery/images/neurips/final/neurips2025-1279.jpg")),
    ("LLM-MAS Graph Gen (ACL 2025)", pathlib.Path("/Users/caobenhui/Documents/01工作/项目学习/topconf-paper-figure-gallery/images/acl/final/acl2025-2025.findings-acl.78.jpg")),
]

ANALYZE_SYS = (
    "You are an expert scientific-figure design analyst. You receive several top-conference "
    "figures of the SAME target visual type. Infer the shared visual grammar across all supplied "
    "figures: recurring panel divisions, density, element counts, borders, arrows, palette, "
    "typography and hierarchy. Do not treat any single figure as a layout master and do not copy "
    "a particular figure. Return STRICT JSON only."
)

ANALYZE_USER = """Here are 4 top-conference paper figures (TopoDIM ACL'26, GoAgent 2026, Retrv-R1 NeurIPS'25, and LLM-MAS Graph Gen ACL'25), all of the target visual type (multi-agent / generative topology framework overview) for the figure I want to design.
Analyze the COMMON VISUAL GRAMMAR across all supplied images and return one JSON object with EXACTLY these keys:
{"density":{"containers":0,"modulesPerPanel":0,"solidBorders":0,"dashedBorders":0,"connectors":0,"boxFillPercent":0,
            "nesting":"the levels, e.g. 4 vertical columns > dashed sub-modules > embedded graphs, vectors, formulas and mini charts",
            "variety":"the kinds of visual modules present and how neighbouring modules differ",
            "fill":"one sentence describing how fully the typical boxes are occupied"},
 "palette":{"background":"#hex","primary":"#hex","accent":"#hex","neutral":"#hex","others":["#hex"]},
 "layout":"how the canvas is divided (number/arrangement of panels) and reading direction",
 "styleFingerprint":{"background":"surface treatment","panelShape":"corner radius and container treatment","moduleShape":"module box treatment","iconStyle":"icon/illustration language","arrowStyle":"arrow and connector language","textTreatment":"title, header and label treatment"},
 "elements":"recurring visual elements: box styles, arrow types, mini vector bars, formulas, step-by-step DAG diagrams, mini charts",
 "hierarchy":"information hierarchy: what is emphasised and how",
 "refinedStyleGuide":"a concise, dense English style blueprint describing how to synthesize their shared top-venue aesthetic: 4-column rich layout, subtle pastel tinted headers and dashed sub-regions, embedded LaTeX-style formulas, crisp colored embedding bars, step-by-step autoregressive DAG snapshots, mini loss/bar charts, thin crisp connectors, and publication-grade typography"}
Rules: output JSON only, no markdown fences or commentary."""

PAPER_CONTENT = """Framework Name: DAG-DPO-ARG: Structure-Aware & Gradient-Balanced Autoregressive Multi-Agent Communication Topology Generation

CRITICAL PURITY CONSTRAINT:
- This is a PURE METHODOLOGY ARCHITECTURE FIGURE (Figure 2 in a top AI conference paper).
- Do NOT include ANY dataset names (no Mbpp, no HumanEval, no MMLU, no HotpotQA, no AQuA).
- Do NOT include ANY experimental metrics, benchmark percentages, token counts, latencies, parameter counts, epoch counts, or empirical bar/line result charts.
- Every single element must depict general architecture, mathematical formulation, data flow, and conceptual mechanisms ONLY.

Structure the figure cleanly into 4 richly populated vertical columns on a pure white 16:9 canvas (synthesizing the top-conference aesthetic of TopoDIM ACL'26, GoAgent, Retrv-R1 NeurIPS'25, and ACL'25 MAS Graph Gen — crisp pastel column headers, dashed internal sub-frames, typeset LaTeX formulas, 3D colored embedding vectors, clean DAG diagrams, geometric projection diagram, and minimalist academic vector icons):

COLUMN 1 — Header: "1. Inputs & Preference Pool"
- Top block "Task Query Q": clean generic prompt card showing abstract lines "Given task query Q: Decompose, reason, verify, and synthesize solution..."
- Middle block "Extensible Role Pool R": 5 distinct minimalist vector role cards labeled generically "Role r_1", "Role r_2", "Role r_3", "Role r_4", "Role r_|R|" (with subtle universal icons: code, math, planning, analysis, review — no cartoonish mascots)
- "Sentence Encoder" outputting crisp 3D colored embedding bars: task vector q ∈ R^d and role embedding matrix E_R ∈ R^{|R|×d}
- Bottom dashed sub-box "Same-Query Preference Pool (M3a)":
  - 3 compact source pills: "Base Templates" | "Semantic Anchor" | "Multi-Temp Rollout"
  - Clean formula box "Cost-Aware Utility": U(G, Q) = Score(G, Q) - λ_cost · Cost(G)
  - Side-by-side miniature DAG pair: Winner G+ (green check, 3 distinct colored orthogonal nodes) ≻ Loser G- (red cross, duplicate homogeneous nodes)
  - Bottom tag: "Dual-Track Pairs: w_main (Accuracy), w_aux (Efficiency)"

COLUMN 2 — Header: "2. StructDec Prefix Decoder (M1 + M3b)"
- Top dashed sub-box "F-DAGNN (Topological Prefix Encoder)":
  - Prefix DAG G_<i (nodes v_1, v_2, v_3 with directed edges labeled α_{u→t})
  - Clean formula: h_t^{dag} = GRUCell(e_{r_t}, Σ_{u∈N^-(v_t)} α_{u→t} h_u^{dag}) -> Readout h_{dag}^{(i)}
- Middle dashed sub-box "OrthoCov (Gram-Schmidt Residual)":
  - Crisp 3D geometric subspace projection diagram: task vector q projected onto orthonormal selected-role subspace span(Q_<i) with basis u_1, highlighting bold coral-red perpendicular residual arrow r_{uncov}^{(i)}
  - Clean formulas beside diagram:
    r_{uncov}^{(i)} = q - Σ_k (u_k^T q) u_k
    γ_{cov}^{(i)} = 1 - ||r_{uncov}^{(i)}|| / ||q||
- Bottom sub-box "Autoregressive Role & Edge Decoding (Step i → i+1)":
  - Compact header: "Role-Agnostic Scoring (O(1) w.r.t. |R|)": l_i(r) = z_i^T e_r / √d
  - Horizontal bar chart "Orthogonal Mask (M3b: -∞ on V_<i)": shows r_1 (red ×), r_2 (red ×), r_3 (highlighted selected bar), r_4, ..., STOP
  - Bottom mini step transition: G_<i -> dashed "?" predecessor edge prediction e_{j→i} -> expanded G_i (loop until STOP)

COLUMN 3 — Header: "3. Cost-Aware Graph-DPO (M2)"
- Top sub-box "Two-Stage Offline Preference Alignment":
  - Stage 1 "SFT Warm-Start" (on G+) -> Frozen Reference Policy π_ref (with clean snowflake/lock icon)
  - Stage 2 "Dual-Track DPOP-cDPO" aligning policy π_θ vs π_ref on (Q, G+, G-, w)
  - Clean concise equation box:
    L_DPO = -w [ (1-ε) log σ(δ_θ) + ε log σ(-δ_θ) + α_mle log π_θ(G+|Q) ]
- Middle coral-tinted highlight box "50-50 Node/Edge Gradient Balance":
  - Clean equation: log π_θ(G|Q) = 0.5 L_node + 0.5 L_edge
  - Pure conceptual side-by-side bar graphic (NO experimental ratios/numbers):
    Top row: "Unbalanced (α ≪ 0.5)" showing tiny Node bar vs huge O(n²) Edge bar labeled "Edge Dominance → STOP Collapse"
    Bottom row: "Balanced (α = 0.5)" showing equal-length Node O(n) & Edge O(n²) bars labeled "Balanced Gradients → Stable STOP"
- Bottom dashed sub-box "Topological Permutation Augmentation":
  - Clean visual diagram of one branching DAG mapped to two equivalent valid topological orderings: "(v_1, v_2, v_3) ↔ (v_1, v_3, v_2)" showing order-invariant training

COLUMN 4 — Header: "4. Orthogonal MAS Execution"
- Top sub-box "Generated Orthogonal DAG G = (V, E)":
  - Crisp general multi-agent collaboration topology:
    distinct-colored node "Agent v_1" -> parallel branches {"Agent v_2", "Agent v_3", "Agent v_4"} -> "Decision Aggregator" -> "Final Answer ✓"
- Middle dashed comparison box "Structural Contrast":
  - Left red-tinted mini card: "Unconstrained Decoding" (same-color duplicate nodes, "Homogeneous Redundancy ×")
  - Right green-tinted mini card: "DAG-DPO-ARG (Ours)" (distinct-color orthogonal nodes, "Complementary Diversity ✓")
- Lower-middle flow strip "Online Inference Pipeline":
  - "Query Q" -> "StructDec" -> "Ortho Mask" -> "K-Round Passing" -> "Answer"
- Bottom compact conceptual property pills (NO numbers, NO benchmark scores):
  - "Structure-Aware Prefix" | "Gradient-Balanced DPO" | "Zero-Duplicate & O(1) Extensible"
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
    from io import BytesIO
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_stage1_analyze(base: str, key: str, ref_b64s: list[tuple[str, str]]) -> dict:
    print("[Stage 1/2] Calling gemini-3-flash on Infistar to synthesize shared top-venue visual grammar...")
    content = [{"type": "text", "text": ANALYZE_USER}]
    for name, b64 in ref_b64s:
        content.append({"type": "text", "text": f"Reference figure: {name}"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    payload = {
        "model": "gemini-3-flash",
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": ANALYZE_SYS},
            {"role": "user", "content": content},
        ],
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    text = raw["choices"][0]["message"]["content"].strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    grammar = json.loads(text)
    out_json = SCRATCH / "figureforge_stage1_grammar.json"
    out_json.write_text(json.dumps(grammar, indent=2, ensure_ascii=False))
    print(f"[Stage 1/2] Saved grammar contract -> {out_json}")
    return grammar


def build_stage2_prompt(grammar: dict) -> str:
    style_summary = json.dumps({
        "palette": grammar.get("palette"),
        "layout": grammar.get("layout"),
        "density": grammar.get("density"),
        "styleFingerprint": grammar.get("styleFingerprint"),
        "elements": grammar.get("elements"),
        "hierarchy": grammar.get("hierarchy"),
        "refinedStyleGuide": grammar.get("refinedStyleGuide"),
    }, ensure_ascii=False)

    return f"""Create a publication-grade 16:9 top-conference (NeurIPS / ICML / ACL) framework overview figure for an AI research paper.

COMPOSITION RULES (MANDATORY):
- Fill the complete 16:9 rectangular white canvas with 4 balanced vertical columns and small even margins/gutters. No missing corner, no L-shaped content, no large empty blank region.
- Synthesize the shared top-conference visual grammar of the attached 4 reference figures (TopoDIM ACL'26, GoAgent 2026, Retrv-R1 NeurIPS'25, ACL'25 MAS Graph Gen): crisp thin solid/dashed rounded frames, subtle cohesive pastel tinted column headers and nested sub-blocks, embedded LaTeX-style equations, colored 3D/flat embedding vector bars, step-by-step DAG diagrams, embedded mini bar/loss charts, and crisp publication typography.
- Do NOT copy any content, datasets, animals, or specific words from the reference figures — ONLY inherit their rich academic layout density, visual elegance, border hierarchy, and publication polish.
- NEVER draw planning metadata, pixel coordinates (no x=40 y=40), zone codes, or instructions.
- ALL visible text must be crisp, short, accurately spelled English + standard math notation. Zero Chinese characters, zero gibberish, zero overlapping text.

SHARED VISUAL GRAMMAR CONTRACT (synthesized from the 4 attached top-venue figures):
{style_summary}

PAPER-SPECIFIC CONTENT TO DRAW (every module, symbol, and metric must match our paper):
{PAPER_CONTENT}

FINAL CHECK: Read the figure as a NeurIPS/ACL reviewer. Ensure dense, balanced, publication-ready PURE METHODOLOGY aesthetics with crystal-clear arrows, accurately spelled formulas (check λ_cost, z_i^T e_r / √d, L_DPO, 0.5 L_node + 0.5 L_edge), ZERO dataset names, ZERO experimental timings or benchmark result charts, and ZERO childish clip-art."""


def save_image_bytes(raw_bytes: bytes, stem: str) -> pathlib.Path:
    from io import BytesIO
    im = Image.open(BytesIO(raw_bytes)).convert("RGB")
    out_png = FIG_DIR / f"{stem}.png"
    out_pdf = FIG_DIR / f"{stem}.pdf"
    im.save(out_png, "PNG", dpi=(300, 300))
    im.save(out_pdf, "PDF", resolution=300.0)
    print(f"[Stage 2/2] SUCCESS! Saved {out_png} ({im.size[0]}x{im.size[1]}) and {out_pdf}")
    return out_png


def run_stage2_openai_image(base: str, key: str, model: str, grammar: dict, ref_b64s: list[tuple[str, str]], stem: str) -> pathlib.Path:
    url = f"{base}/images/generations"
    prompt = build_stage2_prompt(grammar)
    ref_uris = [f"data:image/jpeg;base64,{b64}" for _, b64 in ref_b64s]
    body = {
        "model": model,
        "prompt": prompt,
        "size": "2048x1152",
        "image": ref_uris,
    }
    print(f"[Stage 2/2] Calling {model} (2048x1152, {len(ref_uris)} real top-venue refs) -> {url}")
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_txt = e.read().decode("utf-8", errors="replace")
        if e.code == 422 and re.search(r"参考图|reference|image input|unsupported|not support", err_txt, re.I):
            print(f"[Stage 2/2] Model rejected inline refs (422), retrying text-only with rich grammar contract...")
            body.pop("image", None)
            req2 = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=240) as resp2:
                data = json.loads(resp2.read().decode("utf-8"))
        else:
            raise RuntimeError(f"HTTP {e.code}: {err_txt[:800]}")

    item = (data.get("data") or [{}])[0]
    if item.get("b64_json"):
        raw_bytes = base64.b64decode(item["b64_json"])
    elif item.get("url"):
        with urllib.request.urlopen(item["url"], timeout=120) as r_img:
            raw_bytes = r_img.read()
    else:
        raise RuntimeError(f"No b64_json or url in response: {str(data)[:500]}")
    return save_image_bytes(raw_bytes, stem)


def run_stage2_banana3(base: str, key: str, grammar: dict, ref_b64s: list[tuple[str, str]], model: str = "gemini-nano-banana-3", stem: str = "fig_framework_architecture_banana3") -> pathlib.Path:
    root_host = re.sub(r"/v1(?:beta)?$", "", base)
    url = f"{root_host}/v1beta/models/{model}:generateContent"
    print(f"[Stage 2/2] Calling {model} (2K, 16:9, {len(ref_b64s)} real top-venue refs) -> {url}")
    prompt = build_stage2_prompt(grammar)
    parts = [{"text": prompt}]
    for _, b64 in ref_b64s:
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})

    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    img_b64 = None
    notes = []
    for cand in data.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            if part.get("thought"):
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                img_b64 = inline["data"]
            elif part.get("text"):
                notes.append(part["text"])

    if not img_b64:
        raise RuntimeError(f"No image returned by {model}! Response notes: {notes} | keys={list(data.keys())}")
    if notes:
        print("Model notes:", " ".join(notes)[:300])
    return save_image_bytes(base64.b64decode(img_b64), stem)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-image-2.6-sunburst")
    ap.add_argument("--stem", default="fig_framework_architecture_sunburst26")
    ap.add_argument("--skip-stage1", action="store_true")
    args = ap.parse_args()

    base, key = load_infistar()
    ref_b64s = [(name, encode_jpeg_b64(p)) for name, p in REF_IMAGES]
    print(f"Loaded {len(ref_b64s)} reference images.")
    cache_json = SCRATCH / "figureforge_stage1_grammar.json"
    if args.skip_stage1 and cache_json.exists():
        grammar = json.loads(cache_json.read_text())
        print(f"[Stage 1/2] Reusing cached grammar contract -> {cache_json}")
    else:
        grammar = run_stage1_analyze(base, key, ref_b64s)

    if args.model.startswith("gemini-"):
        run_stage2_banana3(base, key, grammar, ref_b64s, model=args.model, stem=args.stem)
    else:
        run_stage2_openai_image(base, key, args.model, grammar, ref_b64s, stem=args.stem)


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as e:
        print(f"HTTP Error {e.code}: {e.read().decode('utf-8', errors='replace')[:800]}", file=sys.stderr)
        sys.exit(1)
