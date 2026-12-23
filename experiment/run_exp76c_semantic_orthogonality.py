#!/usr/bin/env python3
"""
EXP-76C: Zero-API Semantic Orthogonality & Echo-Chamber Quantification.
Directly parses real multi-agent responses from existing evaluation logs (0 API calls!),
encodes every agent's response with `all-MiniLM-L6-v2`, and computes:
  1. Mean Pairwise Semantic Cosine Similarity (lower = less echo-chamber redundancy)
  2. Effective Rank (exp(Shannon entropy of normalized singular values) of response matrix;
     higher ratio eff_rank / num_responses = more orthogonal / diverse perspectives)
  3. Token redundancy & response count per task

Compares Complete vs. G-Designer vs. SparoDAG on MMLU-Pro (160) & HumanEval+ (124).
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

GDESIGNER_ROOT = Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner")
OUT_DIR = Path("/Users/caobenhui/Documents/01工作/项目学习/魔改idea/arg-designer-agent/results/exp76c_semantic_orthogonality")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_eval_responses_by_task(log_path: Path, max_tasks: int = 160) -> Dict[str, List[str]]:
    """Parse real agent responses grouped by task prompt signature from GDesigner logs (eval phase)."""
    text = log_path.read_text(errors="replace")
    # Focus on eval phase if marker exists
    eval_markers = ["Batch 11 [eval]", "[eval]"]
    start_idx = 0
    for mk in eval_markers:
        pos = text.find(mk)
        if pos != -1:
            start_idx = pos
            break
    text = text[start_idx:]

    blocks = text.split("################system prompt:")
    task_resps: Dict[str, List[str]] = defaultdict(list)
    order: List[str] = []

    for b in blocks[1:]:
        if "################user prompt:" not in b or "################response:" not in b:
            continue
        sys_p = b.split("################user prompt:")[0]
        # Skip final decision maker node — only measure inter-agent collaboration responses
        if "top decision-maker" in sys_p.lower() or "decision" in sys_p[:80].lower():
            continue
        rest = b.split("################user prompt:")[1]
        user_p = rest.split("################response:")[0]
        resp = rest.split("################response:")[1].split("################")[0].strip()
        if len(resp) < 15:
            continue
        # Extract canonical task snippet (first 120 chars after "The task is:" or "Question:")
        m = re.search(r"(?:The task is:|Question:)\s*(.{30,140})", user_p, flags=re.S)
        if not m:
            continue
        key = re.sub(r"\s+", " ", m.group(1)).strip()[:100]
        if key not in task_resps:
            if len(order) >= max_tasks:
                continue
            order.append(key)
        task_resps[key].append(resp[:1000])

    return {k: task_resps[k] for k in order if len(task_resps[k]) >= 2}


def compute_orthogonality_metrics(task_resps: Dict[str, List[str]], sm: SentenceTransformer) -> Dict[str, float]:
    """Compute pairwise cosine redundancy, effective rank, normalized diversity, and call counts."""
    all_texts: List[str] = []
    slices: List[Tuple[int, int]] = []
    for k, resps in task_resps.items():
        s0 = len(all_texts)
        all_texts.extend(resps)
        slices.append((s0, len(all_texts)))

    if not all_texts:
        return {}

    embs = sm.encode(all_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pairwise_sims = []
    eff_ranks = []
    norm_eff_ranks = []
    max_sims = []
    counts = []

    for s0, s1 in slices:
        M = embs[s0:s1]  # [m, d], unit norm rows
        m = M.shape[0]
        counts.append(m)
        sim_mat = M @ M.T
        iu = np.triu_indices(m, k=1)
        off_diag = sim_mat[iu]
        pairwise_sims.append(float(off_diag.mean()))
        max_sims.append(float(off_diag.max()))

        # Effective rank (Roy & Vetterli 2007): exp(H(sigma_i / sum sigma))
        svals = np.linalg.svd(M, compute_uv=False)
        svals = svals[svals > 1e-12]
        p = svals / svals.sum()
        ent = -float(np.sum(p * np.log(p)))
        er = math.exp(ent)
        eff_ranks.append(er)
        norm_eff_ranks.append(er / m)  # fraction of non-redundant semantic dimensions per agent call!

    return {
        "tasks_analyzed": len(slices),
        "total_agent_responses": len(all_texts),
        "avg_responses_per_task": round(float(np.mean(counts)), 2),
        "mean_pairwise_cosine_sim": round(float(np.mean(pairwise_sims)), 4),
        "max_pairwise_cosine_sim": round(float(np.mean(max_sims)), 4),
        "effective_rank": round(float(np.mean(eff_ranks)), 3),
        "orthogonality_efficiency_ratio": round(float(np.mean(norm_eff_ranks)), 4),
    }


def main() -> None:
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    targets = [
        ("MMLU-Pro", "Complete (10-edge)", GDESIGNER_ROOT / "logs/baselines/complete_mmlu_pro_seed42.log"),
        ("MMLU-Pro", "G-Designer", GDESIGNER_ROOT / "logs/mmlu_pro/mmlu_pro_baseline_gcn_seed42.log"),
        ("MMLU-Pro", "SparoDAG (Ours)", GDESIGNER_ROOT / "logs/mmlu_pro/mmlu_pro_dagma_grpo_prune_seed42.log"),
        ("HumanEval+", "Complete (10-edge)", GDESIGNER_ROOT / "logs/baselines/complete_humaneval_plus_seed42.log"),
        ("HumanEval+", "G-Designer", GDESIGNER_ROOT / "logs/humaneval-plus/hep_baseline_gcn_seed42.log"),
        ("HumanEval+", "SparoDAG (Ours)", GDESIGNER_ROOT / "logs/humaneval-plus/hep_dagma_grpo_prune_seed42.log"),
    ]

    summary = {}
    for dom, method, path in targets:
        if not path.exists():
            print(f"[SKIP] Missing: {path}")
            continue
        resps = parse_eval_responses_by_task(path, max_tasks=160)
        metrics = compute_orthogonality_metrics(resps, sm)
        summary.setdefault(dom, {})[method] = metrics
        print(f"[{dom:10s} | {method:18s}] {json.dumps(metrics, ensure_ascii=False)}", flush=True)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved EXP-76C summary -> {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
