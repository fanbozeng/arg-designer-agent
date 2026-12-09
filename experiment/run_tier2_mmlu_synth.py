"""Stage B (Tier 2 Pilot on MMLU-Pro): CoT-Self-Instruct + 3-Level Decontamination + Cold-Start + Eval.

Pipeline:
  1. Seed Synthesis: Generate ~42 candidate MMLU-Pro-style multiple-choice questions from `dataset[0:30]`,
     with 2x independent forward consistency checks.
  2. 3-Level Decontamination Funnel against all 160 test tasks (`dataset[40:]`):
     - Level 1: 8-gram Jaccard <= 0.35
     - Level 2: MiniLM cosine similarity <= 0.85 (gray zone [0.70, 0.85] -> Level 3)
     - Level 3: LLM semantic isomorphism judge
     Saves `decontamination_audit.json`.
  3. Cold-Start on top 30 clean synthetic tasks across [Chain-2, Chain-3, Star-4], merged with
     original 30-task `cold_start_pool.pt` (60 tasks total).
  4. Train `Full-v2 (Tier 1+2)` using Stage A1 CV-best hparams and evaluate on all 160 test tasks.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer
from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.run_pilot_dag_dpo_general import (
    collect_cold_start_pool,
    eval_variant,
    get_domain_config,
)
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    extract_choice_letter,
    format_task,
    load_benchmark,
    read_counters,
    reset_counters,
)
from experiment.train_dag_dpo import build_preference_pairs, train_dag_dpo
from mas_framework.llm.llm_registry import LLMRegistry


def ngrams(text: str, n: int = 8) -> Set[Tuple[str, ...]]:
    toks = re.findall(r"\w+", text.lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def max_ngram_jaccard(cand_text: str, test_ngrams_list: List[Set[Tuple[str, ...]]], n: int = 8) -> float:
    c_ng = ngrams(cand_text, n=n)
    if not c_ng:
        return 0.0
    best = 0.0
    for t_ng in test_ngrams_list:
        if not t_ng:
            continue
        inter = len(c_ng & t_ng)
        if inter > 0:
            j = inter / float(len(c_ng | t_ng))
            if j > best:
                best = j
    return best


def parse_synth_json(raw: str) -> Dict[str, Any] | None:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    q = str(obj.get("question", "")).strip()
    opts = obj.get("options", [])
    ans = str(obj.get("answer", "")).strip().upper()
    if len(q) < 20 or not isinstance(opts, list) or len(opts) < 4 or len(ans) != 1 or ans not in "ABCDEFGHIJ":
        return None
    idx = ord(ans) - ord("A")
    if idx >= len(opts):
        return None
    return {"question": q, "options": [str(o) for o in opts[:10]], "answer": ans, "answer_index": idx}


async def synthesize_and_decontaminate(
    train_seeds: List[Dict[str, Any]],
    eval_data: List[Dict[str, Any]],
    sentence_model: SentenceTransformer,
    out_dir: Path,
    target_n: int = 30,
    llm_name: str = "qwen-flash",
    synth_base_url: str = "",
    synth_api_key: str = "",
    skip_weak_consistency: bool = False,
) -> List[Dict[str, Any]]:
    synth_cache = out_dir / "synth_questions.json"
    if synth_cache.exists():
        print(f"[Tier2] Reusing cached clean synthetic questions: {synth_cache}", flush=True)
        return json.loads(synth_cache.read_text(encoding="utf-8"))

    if synth_base_url and synth_api_key:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(base_url=synth_base_url, api_key=synth_api_key)

        async def _call_synth(prompt_txt: str, temp: float = 0.8, max_tok: int = 900) -> str:
            resp = await client.chat.completions.create(
                model=llm_name,
                messages=[{"role": "user", "content": prompt_txt}],
                temperature=temp,
                max_tokens=max_tok,
            )
            return resp.choices[0].message.content or ""
    else:
        llm = LLMRegistry.get(llm_name)

        async def _call_synth(prompt_txt: str, temp: float = 0.8, max_tok: int = 700) -> str:
            return await llm.agen([{"role": "user", "content": prompt_txt}], temperature=temp, max_tokens=max_tok)

    test_texts = [format_task("mmlu_pro", r) for r in eval_data]
    test_ngrams = [ngrams(t, n=8) for t in test_texts]
    test_embs = sentence_model.encode(test_texts, normalize_embeddings=True)

    reset_counters()
    t0 = time.time()

    # Step 1: Generate ~42 candidate questions from 30 seeds (1.4x buffer)
    n_gen = 42
    gen_coros = []
    for i in range(n_gen):
        seed_rec = train_seeds[i % len(train_seeds)]
        seed_txt = format_task("mmlu_pro", seed_rec)[:900]
        prompt = (
            "You are an expert exam writer for MMLU-Pro (challenging college-level interdisciplinary multiple-choice).\n"
            "Inspired by the difficulty and style of the reference question below, create ONE brand-new, "
            "self-contained, challenging multiple-choice question with 6 to 10 options (A-J) on a related or adjacent "
            "scientific/analytical concept. Ensure the question requires genuine multi-step reasoning and has one "
            "unambiguously correct answer. Do NOT copy or lightly paraphrase the reference question.\n\n"
            f"Reference:\n{seed_txt}\n\n"
            "Output ONLY valid JSON with keys: \"question\" (str), \"options\" (list of 6-10 option strings without A/B prefixes), "
            "\"answer\" (single uppercase letter A-J)."
        )
        gen_coros.append(_call_synth(prompt, temp=0.8, max_tok=900))

    raw_gens = await asyncio.gather(*gen_coros, return_exceptions=True)
    parsed: List[Dict[str, Any]] = []
    for idx, rg in enumerate(raw_gens):
        if isinstance(rg, Exception):
            continue
        item = parse_synth_json(str(rg))
        if item is not None:
            item["task_id"] = f"mmlu_synth_{idx}"
            item["id"] = item["task_id"]
            parsed.append(item)

    # Step 2: Optional 2x independent forward consistency check (skip when using strong teacher model)
    if skip_weak_consistency:
        consistent = parsed
    else:
        cons_coros = []
        for item in parsed:
            qt = format_task("mmlu_pro", item)
            p = f"{qt}\nSolve step by step and end with: The answer is <LETTER>."
            cons_coros.append(_call_synth(p, temp=0.7, max_tok=700))
            cons_coros.append(_call_synth(p, temp=0.7, max_tok=700))

        cons_res = await asyncio.gather(*cons_coros, return_exceptions=True)
        consistent = []
        for i, item in enumerate(parsed):
            r1, r2 = cons_res[2 * i], cons_res[2 * i + 1]
            if isinstance(r1, Exception) or isinstance(r2, Exception):
                continue
            a1 = extract_choice_letter(str(r1))
            a2 = extract_choice_letter(str(r2))
            if a1 and a1 == a2 and a1 == item["answer"]:
                consistent.append(item)

    # Step 3: 3-Level Decontamination Funnel
    audit = {
        "generated_raw": len(raw_gens),
        "parsed_valid": len(parsed),
        "consistency_passed": len(consistent),
        "rejected_level1_ngram": 0,
        "rejected_level2_embedding": 0,
        "gray_zone_checked_level3": 0,
        "rejected_level3_llm": 0,
        "accepted_clean": 0,
        "max_residual_emb_sim": 0.0,
    }

    clean_pool: List[Dict[str, Any]] = []
    gray_items: List[Tuple[Dict[str, Any], float, int]] = []

    if consistent:
        cand_texts = [format_task("mmlu_pro", it) for it in consistent]
        cand_embs = sentence_model.encode(cand_texts, normalize_embeddings=True)
        sims_mat = cand_embs @ test_embs.T  # [C, N_test]

        for i, it in enumerate(consistent):
            j_max = max_ngram_jaccard(cand_texts[i], test_ngrams, n=8)
            if j_max > 0.35:
                audit["rejected_level1_ngram"] += 1
                continue
            max_idx = int(np.argmax(sims_mat[i]))
            max_sim = float(sims_mat[i, max_idx])
            if max_sim > 0.85:
                audit["rejected_level2_embedding"] += 1
                continue
            if max_sim >= 0.70:
                gray_items.append((it, max_sim, max_idx))
            else:
                clean_pool.append(it)
                audit["max_residual_emb_sim"] = max(audit["max_residual_emb_sim"], max_sim)

    if gray_items:
        audit["gray_zone_checked_level3"] = len(gray_items)
        judge_coros = []
        for it, _, max_idx in gray_items:
            p = (
                "Determine if Question A is a paraphrase or near-duplicate of Question B (same core facts/numbers/solution).\n"
                f"Question A:\n{format_task('mmlu_pro', it)[:500]}\n\n"
                f"Question B:\n{test_texts[max_idx][:500]}\n\n"
                "Reply ONLY 'DUPLICATE' or 'DISTINCT'."
            )
            judge_coros.append(_call_synth(p, temp=0.0, max_tok=20))
        j_res = await asyncio.gather(*judge_coros, return_exceptions=True)
        for (it, max_sim, _), jr in zip(gray_items, j_res):
            verdict = "" if isinstance(jr, Exception) else str(jr).upper()
            if "DUPLICATE" in verdict:
                audit["rejected_level3_llm"] += 1
            else:
                clean_pool.append(it)
                audit["max_residual_emb_sim"] = max(audit["max_residual_emb_sim"], max_sim)

    final_clean = clean_pool[:target_n]
    audit["accepted_clean"] = len(final_clean)
    audit["synth_and_decontam_stats"] = read_counters()
    audit["elapsed_s"] = round(time.time() - t0, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "decontamination_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    synth_cache.write_text(json.dumps(final_clean, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Tier2 Audit] {json.dumps(audit)}", flush=True)
    return final_clean


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synth_model", default="qwen-flash")
    parser.add_argument("--out_dir", default="results/tier2_mmlu_pro")
    parser.add_argument("--skip_consistency", action="store_true")
    cli_args = parser.parse_args()

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"
    torch.manual_seed(42)
    np.random.seed(42)

    b = "mmlu_pro"
    cfg = get_domain_config(b)
    out_dir = REPO_ROOT / cli_args.out_dir
    orig_dir = REPO_ROOT / f"results/pilot_dag_dpo_{b}"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset, _ = load_benchmark(b)
    train_seeds = dataset[:30]
    eval_data = dataset[TRAIN_SPLIT_SIZE:]  # all 160 test tasks

    sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    role_names = list(cfg["roles_dict"].keys())
    role_to_id = {r: i for i, r in enumerate(role_names)}
    id_to_role = {i: r for i, r in enumerate(role_names)}
    role_emb_map = {r: torch.tensor(sentence_model.encode(f"{r}: {cfg['roles_dict'][r]}")).float() for r in role_names}

    # 1. Synthesize + 3-Level Decontaminate
    clean_synth = await synthesize_and_decontaminate(
        train_seeds,
        eval_data,
        sentence_model,
        out_dir,
        target_n=30,
        llm_name=cli_args.synth_model,
        synth_base_url=os.environ.get("SYNTH_BASE_URL", ""),
        synth_api_key=os.environ.get("SYNTH_API_KEY", ""),
        skip_weak_consistency=cli_args.skip_consistency,
    )

    # 2. Cold-Start on clean synthetic tasks & merge with original 30-task pool
    synth_pool = await collect_cold_start_pool(
        b, cfg, clean_synth, sentence_model, role_emb_map, out_dir / "synth_cold_start_pool.pt"
    )
    orig_pool = torch.load(orig_dir / "cold_start_pool.pt", map_location="cpu", weights_only=False)
    merged_raw = {**orig_pool, **synth_pool}
    cands_by_task = {
        tid: [c for c in cs if c.graph.number_of_nodes() >= 2]
        for tid, cs in merged_raw.items()
    }

    pos_cands, pref_pairs, _ = build_preference_pairs(
        cands_by_task, lam=0.05, lexicographic=True, w_main=1.0, w_aux=0.1, dag_aug_perms=3, seed=42
    )
    print(f"[Tier2 Merged Pool] tasks={len(cands_by_task)}, pos={len(pos_cands)}, pairs={len(pref_pairs)}", flush=True)

    # 3. Train Full-v2 (Tier 1+2) with Stage A1 CV-best hparams
    a = Args().update_args()
    a.device = "cpu"
    a.dataset = cfg["arg_dataset"]
    a.dataset_name = cfg["arg_dataset"]
    a.data_dir = str(orig_dir)
    a.role_mapping = role_to_id
    a.id_to_role = id_to_role
    a.START_TOKEN_ID = len(role_to_id)
    a.END_TOKEN_ID = len(role_to_id) + 1
    a.is_dag = True
    a.max_prev_node = 4
    a.max_head_and_tail = None
    a.use_struct_dec = True
    a.struct_d_model = 64
    stats = {"max_num_nodes": 5, "min_num_nodes": 2, "num_node_labels": len(role_to_id) + 2, "num_edge_labels": 1, "agent_nums": 4}
    # Seed before construction as well as inside train_dag_dpo: initialization
    # happens before the trainer's own seed reset.
    torch.manual_seed(42)
    model = ARGDesigner(a, stats)

    tr_stats = train_dag_dpo(
        model,
        pos_cands,
        pref_pairs,
        use_graph_dpo=True,
        sft_epochs=5,
        dpo_epochs=10,
        lr_sft=3e-4,
        lr_dpo=5e-5,
        beta=0.15,
        alpha_dpo=1.0,
        alpha_mle=0.1,
        lam_pop=0.5,
        batch_size=8,
        seed=42,
        verbose=True,
    )

    # Keep the exact locally trained policy so zero-API decoder diagnostics can
    # inspect its probabilities without retraining or repeating the benchmark.
    checkpoint_path = out_dir / "v2_model_checkpoint.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "args": vars(a),
        "data_statistics": stats,
        "role_mapping": role_to_id,
        "id_to_role": id_to_role,
        "train_stats": tr_stats,
    }, checkpoint_path)

    # 4. Evaluate on all 160 MMLU-Pro test tasks
    per_task_path = out_dir / "v2_per_task_predictions.json"
    ev_out = await eval_variant(
        b, cfg, "Full-v2 (Tier 1+2: Synth+Decontam)", model, eval_data, sentence_model,
        per_task_out_path=per_task_path,
    )
    ev_out["train_stats"] = tr_stats
    ev_out["checkpoint_path"] = str(checkpoint_path)

    summary = {
        "benchmark": b,
        "n_orig_train": len(orig_pool),
        "n_synth_train": len(synth_pool),
        "n_eval": len(eval_data),
        "tier2_result": ev_out,
    }
    out_path = out_dir / "tier2_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Tier2 Done] MMLU-Pro Acc={ev_out['acc']*100:.2f}% | Nodes={ev_out['avg_nodes']:.2f} | Tok={ev_out['total_tokens']/1e3:.1f}K -> {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
