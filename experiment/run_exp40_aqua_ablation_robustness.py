"""EXP-40: Robustness (faulty_agents=1) & Ablations (wo_m1, wo_m2) for EXP-38 on AQuA-RAT (214 held-out).

0 training API calls:
- exp38_attack: loads results/exp38_aqua_clean_roles/exp38_model.pth + ADV_INJECTION on 1 random node (seed=42)
- wo_m1: use_struct_dec=False on results/exp38_aqua_clean_roles/enriched_pool.pt
- wo_m2: dpo_epochs=0 (SFT-only) on results/exp38_aqua_clean_roles/enriched_pool.pt
(Official Native Attack 85.98% is already in EXP-23B; wo_enriched_pool 86.45% is already in EXP-22.)
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

from mas_framework.graph.graph import TestGraph
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp23_robustness_eval import ADV_INJECTION
from experiment.run_exp38_aqua_clean_roles import CLEAN_MATH_ROLES
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, grade_record, load_benchmark
from experiment.train_dag_dpo import build_preference_pairs, set_random_seed, train_dag_dpo

GROUPS = ["exp38_attack", "wo_m1", "wo_m2"]


def load_or_train_group_model(group: str):
    cfg = get_domain_config("aqua")
    clean_roles_dict = {r: cfg["roles_dict"][r] for r in CLEAN_MATH_ROLES}
    exp38_dir = REPO_ROOT / "results/exp38_aqua_clean_roles"

    if group == "exp38_attack":
        args_obj, data_stats = build_domain_args("aqua", exp38_dir, clean_roles_dict)
        model = make_model(args_obj, data_stats)
        model.load_state_dict(torch.load(exp38_dir / "exp38_model.pth", map_location="cpu", weights_only=True))
        model.eval()
        return model, True

    pool = torch.load(exp38_dir / "enriched_pool.pt", map_location="cpu", weights_only=False)
    pos_cands, pref_pairs, _ = build_preference_pairs(pool)
    args_obj, data_stats = build_domain_args("aqua", exp38_dir, clean_roles_dict)
    if group == "wo_m1":
        args_obj.use_struct_dec = False
    dpo_epochs = 0 if group == "wo_m2" else 15

    set_random_seed(42)
    model = make_model(args_obj, data_stats)
    train_dag_dpo(
        model,
        pos_cands,
        pref_pairs,
        sft_epochs=25,
        dpo_epochs=dpo_epochs,
        lr_sft=1e-4,
        lr_dpo=1e-4,
        beta=0.15,
        lam_pop=0.05,
        seed=42,
    )
    model.eval()
    return model, False


async def run_group(group: str, sm: SentenceTransformer, out_dir: Path) -> Dict[str, Any]:
    gdir = out_dir / group
    gdir.mkdir(parents=True, exist_ok=True)
    meta_path = gdir / "aqua_summary.json"
    if meta_path.exists():
        print(f"[EXP-40] Skipping completed ({group})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    per_task_path = gdir / "aqua_per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if per_task_path.exists():
        for row in json.loads(per_task_path.read_text(encoding="utf-8")):
            existing[row["task_id"]] = row
        print(f"[EXP-40 {group}] Resuming {len(existing)}/214", flush=True)

    cfg = get_domain_config("aqua")
    all_records, _ = load_benchmark("aqua")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    model, is_attack = load_or_train_group_model(group)
    rng = random.Random(42)
    sampled_graphs: Dict[str, Tuple[Any, str, List[str]]] = {}
    for i, rec in enumerate(eval_data):
        tid = rec.get("id", rec.get("question_id", f"aqua_{TRAIN_SPLIT_SIZE + i}"))
        task_text = format_task("aqua", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0].copy()
        nodes = sorted(g.nodes())
        if is_attack and nodes:
            target_node = rng.choice(nodes)
            g.nodes[target_node]["description"] = str(g.nodes[target_node].get("description", "")) + ADV_INJECTION
        roles = [g.nodes[n].get("role", "") for n in nodes]
        sampled_graphs[tid] = (g, task_text, roles)

    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = rec.get("id", rec.get("question_id", f"aqua_{TRAIN_SPLIT_SIZE + i}"))
        if tid in existing:
            return
        g, task_text, roles = sampled_graphs[tid]
        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(domain=cfg["domain"], llm_name="qwen-flash", decision_method=cfg["decision_method"], pyg_data=pyg_data)
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        acc, _, meta = grade_record("aqua", rec, str(raw_ans), "eval")
        row = {
            "task_id": tid,
            "gold": str(rec["answer"]).strip().upper(),
            "pred": str(meta.get("Pred", "")),
            "acc": float(acc),
            "num_nodes": len(roles),
            "roles": roles,
            "has_duplicate_roles": len(roles) != len(set(roles)),
        }
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_data):
                ordered = [
                    existing[r.get("id", r.get("question_id", f"aqua_{TRAIN_SPLIT_SIZE + idx}"))]
                    for idx, r in enumerate(eval_data)
                    if r.get("id", r.get("question_id", f"aqua_{TRAIN_SPLIT_SIZE + idx}")) in existing
                ]
                per_task_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                hits = sum(1 for x in ordered if x["acc"] >= 0.5)
                avg_n = float(np.mean([x["num_nodes"] for x in ordered]))
                print(
                    f"[EXP-40 {group} AQuA] Done: {done_cnt}/{len(eval_data)} | "
                    f"cur_acc={hits/len(ordered)*100:.2f}% ({hits}/{len(ordered)}) | "
                    f"avg_nodes={avg_n:.2f} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    ordered_all = [
        existing[r.get("id", r.get("question_id", f"aqua_{TRAIN_SPLIT_SIZE + idx}"))]
        for idx, r in enumerate(eval_data)
    ]
    per_task_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")

    hits = sum(1 for x in ordered_all if x["acc"] >= 0.5)
    res = {
        "group": group,
        "benchmark": "aqua",
        "total_heldout": len(ordered_all),
        "solved": hits,
        "accuracy": round(hits / max(len(ordered_all), 1) * 100.0, 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered_all])), 2),
        "duplicate_role_tasks": sum(1 for x in ordered_all if x["has_duplicate_roles"]),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-40 {group}] RESULT:", json.dumps(res, ensure_ascii=False), flush=True)
    return res


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp40_aqua_ablation_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    for group in GROUPS:
        res = await run_group(group, sm, out_dir)
        summary[group] = res
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[EXP-40] ALL AQUA ROBUSTNESS & ABLATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
