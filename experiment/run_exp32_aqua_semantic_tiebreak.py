"""EXP-32: AQuA Semantic Tie-Breaking Positive Selection + Fake-Role Filtering.

Reuses cached enriched_pool.pt (0 enrichment API calls), filters out 'Fake' role candidates,
breaks ties among max-score min-node candidates by task-role cosine similarity so Mathematician
becomes the learned prior, verifies 30-task local sampling, then evaluates all 214 AQuA tasks.
"""

from __future__ import annotations

import asyncio
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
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

from experiment.run_exp18_domain_pilot import build_domain_args, make_model, score_domain_graph
from experiment.run_pilot_dag_dpo_general import get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, load_benchmark
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo


def filter_and_select_pos(pool: Dict[str, List[Any]], role_embs: Dict[str, Any]):
    clean_pool = {}
    pos_cands = []
    for tid, cands in pool.items():
        valid = [c for c in cands if "Fake" not in [c.graph.nodes[n]["role"] for n in c.graph.nodes()]]
        if not valid:
            valid = list(cands)
        clean_pool[tid] = valid
        t_emb = F.normalize(valid[0].task_embedding.float().unsqueeze(0), dim=-1)

        def key_fn(c):
            roles = [c.graph.nodes[n]["role"] for n in sorted(c.graph.nodes())]
            sims = []
            for r in roles:
                if r in role_embs:
                    re = role_embs[r]
                    rt = re.float() if isinstance(re, torch.Tensor) else torch.tensor(re, dtype=torch.float32)
                    sims.append(float((t_emb * F.normalize(rt.unsqueeze(0), dim=-1)).sum().item()))
            mean_sim = sum(sims) / max(len(sims), 1)
            # Primary: highest score; Secondary: fewest nodes (2-node); Tertiary: highest semantic similarity
            return (round(float(c.score), 4), -len(roles), mean_sim)

        pos_cands.append(max(valid, key=key_fn))
    _, pairs, _ = build_preference_pairs(clean_pool)
    return pos_cands, pairs, clean_pool


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp32_aqua_math_roles"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = get_domain_config("aqua")
    all_records, _ = load_benchmark("aqua")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    data_dir = REPO_ROOT / "results/pilot_dag_dpo_aqua"
    role_embs = pickle.load(open(data_dir / "precomputed_role_embeddings.pkl", "rb"))
    pool = torch.load(REPO_ROOT / "results/exp28_from_scratch/aqua/enriched_pool.pt", map_location="cpu", weights_only=False)

    pos_cands, pref_pairs, clean_pool = filter_and_select_pos(pool, role_embs)
    pos_dist = Counter(tuple(c.graph.nodes[n]["role"] for n in sorted(c.graph.nodes())) for c in pos_cands)
    print("[EXP-32] Selected SFT pos_cands role distribution:", pos_dist.most_common(6), flush=True)

    args_obj, data_stats = build_domain_args("aqua", data_dir, cfg["roles_dict"])
    set_random_seed(42)
    model = make_model(args_obj, data_stats)
    train_dag_dpo(
        model,
        pos_cands,
        pref_pairs,
        sft_epochs=25,
        dpo_epochs=10,
        lr_sft=1e-4,
        lr_dpo=1e-4,
        beta=0.15,
        lam_pop=0.05,
        seed=42,
    )
    model.eval()

    # Local 0-API verification on training tasks
    local_combos = Counter()
    local_nodes = []
    for cands in clean_pool.values():
        g = model.sample(num_samples=1, batch_size=1, task_embedding=cands[0].task_embedding, no_repeat_roles=True)[0]
        rt = tuple(g.nodes[n]["role"] for n in sorted(g.nodes()))
        local_combos[rt] += 1
        local_nodes.append(len(rt))
    print(f"[EXP-32] Local sample avg_nodes={np.mean(local_nodes):.2f} | top combos: {local_combos.most_common(5)}", flush=True)

    # Full 214-task AQuA Held-Out Eval
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    sem = asyncio.Semaphore(6)
    lock = asyncio.Lock()
    done_cnt = 0
    correct_cnt = 0

    async def eval_one(idx: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done_cnt, correct_cnt
        task_text = format_task("aqua", rec)
        tid = rec.get("task_id", f"aqua_{TRAIN_SPLIT_SIZE + idx}")
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        roles = [g.nodes[n]["role"] for n in sorted(g.nodes())]
        async with sem:
            acc, _, tok = await score_domain_graph("aqua", cfg, rec, g, llm_name="qwen-flash")
        async with lock:
            done_cnt += 1
            correct_cnt += int(acc >= 0.5)
            if done_cnt % 20 == 0 or done_cnt == len(eval_data):
                print(f"[EXP-32 AQuA] Progress: {done_cnt}/{len(eval_data)} | Acc={correct_cnt/done_cnt*100:.2f}% ({correct_cnt}/{done_cnt})", flush=True)
        return {
            "task_id": tid,
            "acc": float(acc),
            "num_nodes": len(roles),
            "roles": roles,
            "has_duplicate_roles": len(roles) != len(set(roles)),
            "tokens": tok,
        }

    results = await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    (out_dir / "aqua_exp32_per_task.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "benchmark": "aqua",
        "accuracy": float(np.mean([r["acc"] for r in results])) * 100.0,
        "correct": int(sum(r["acc"] for r in results)),
        "total": len(results),
        "avg_nodes": float(np.mean([r["num_nodes"] for r in results])),
        "duplicate_role_tasks": sum(1 for r in results if r["has_duplicate_roles"]),
        "top_role_combos": [[list(k), v] for k, v in Counter(tuple(r["roles"]) for r in results).most_common(5)],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-32 AQuA] FINAL SUMMARY:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
