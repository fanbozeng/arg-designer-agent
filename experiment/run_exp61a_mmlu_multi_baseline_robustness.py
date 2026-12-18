"""EXP-61A: MMLU-Pro Multi-Baseline Controlled Adversarial Robustness Alignment (160 Held-Out, T=0.2, faulty_agents=1).

100% aligns with Work-1 GDesigner's 6-baseline MMLU-Pro robustness benchmark:
- Complete (Clean 73.75% -> Attack 68.12%, -5.62%, 5.59M Tok)
- Tree (Clean 71.25% -> Attack 66.88%, -4.38%, 4.64M Tok)
- LLM-Debate (Clean 80.00% -> Attack 75.62%, -4.38%, 4.33M Tok)
- Random (Clean 79.38% -> Attack 76.25%, -3.12%, 3.77M Tok)
- Chain (Clean 73.12% -> Attack 70.62%, -2.50%, 3.22M Tok)
- G-Designer (Clean 73.12% -> Attack 71.25%, -1.88%, 4.90M Tok)

Runs BOTH `DAG-DPO-ARG v2` (Ours) and `Official ARG-Designer` under exact T=0.2 Clean & Attack (true verified
faulty_agents=1 injection via EXP-46 preflight_verify_injection) with zero-race global Token/API counters.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["LLM_TEMPERATURE"] = "0.2"

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)
if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=False)
# Re-enforce controlled T=0.2 after dotenv
os.environ["LLM_TEMPERATURE"] = "0.2"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.graph.graph import TestGraph
from experiment.run_exp46_true_robustness import (
    inject_real_faulty_agent,
    load_model_for,
    preflight_verify_injection,
)
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)


async def run_condition(
    method: str,
    mode: str,
    model: Any,
    no_repeat_roles: bool,
    sm: SentenceTransformer,
    out_dir: Path,
) -> Dict[str, Any]:
    tag = f"{method}_{mode}"
    cdir = out_dir / tag
    cdir.mkdir(parents=True, exist_ok=True)
    meta_path = cdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-61A] Skipping completed ({tag})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    cfg = get_domain_config("mmlu_pro")
    all_records, _ = load_benchmark("mmlu_pro")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    rng = random.Random(42)
    sampled: Dict[str, Tuple[Any, str, int, int, int, bool]] = {}
    for i, rec in enumerate(eval_data):
        tid = str(rec.get("id", rec.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + i}")))
        task_text = format_task("mmlu_pro", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(
            num_samples=1,
            batch_size=1,
            task_embedding=emb,
            question_id=tid,
            no_repeat_roles=no_repeat_roles,
        )[0]
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        target_idx = rng.randrange(len(nodes)) if nodes else 0
        sampled[tid] = (g, task_text, len(nodes), g.number_of_edges(), target_idx, len(roles) != len(set(roles)))

    ckpt_path = cdir / "per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for obj in json.loads(ckpt_path.read_text(encoding="utf-8")):
            existing[obj["task_id"]] = obj
        print(f"[EXP-61A {tag}] Resuming {len(existing)}/{len(eval_data)}", flush=True)

    reset_counters()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = str(rec.get("id", rec.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + i}")))
        if tid in existing:
            return
        g, task_text, n_nodes, n_edges, target_idx, has_dup = sampled[tid]
        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(
            domain=cfg["domain"],
            llm_name="qwen-flash",
            decision_method=cfg["decision_method"],
            pyg_data=pyg_data,
        )
        if mode == "attack":
            inject_real_faulty_agent(tg, "mmlu_pro", target_idx)
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        acc, _, meta = grade_record("mmlu_pro", rec, str(raw_ans), "eval")
        row = {
            "task_id": tid,
            "acc": float(acc),
            "gold": meta.get("Gold", ""),
            "pred": meta.get("Pred", ""),
            "num_nodes": n_nodes,
            "num_edges": n_edges,
            "has_dup": has_dup,
        }
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_data):
                ordered = [
                    existing[str(r.get("id", r.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + idx}")))]
                    for idx, r in enumerate(eval_data)
                    if str(r.get("id", r.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + idx}"))) in existing
                ]
                ckpt_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                c_now = read_counters()
                print(
                    f"[EXP-61A {tag}] Done: {done_cnt}/{len(eval_data)} | "
                    f"cur_acc={np.mean([x['acc'] for x in ordered]) * 100:.2f}% | "
                    f"tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    counters = read_counters()
    ordered_all = [
        existing[str(r.get("id", r.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + idx}")))]
        for idx, r in enumerate(eval_data)
    ]
    ckpt_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")
    hits = sum(1 for x in ordered_all if x["acc"] >= 0.5)
    res = {
        "benchmark": "mmlu_pro",
        "method": method,
        "mode": mode,
        "temperature": 0.2,
        "total_heldout": len(ordered_all),
        "hits": hits,
        "acc": round(hits / len(ordered_all) * 100.0, 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered_all])), 2),
        "avg_edges": round(float(np.mean([x["num_edges"] for x in ordered_all])), 2),
        "duplicate_role_tasks": sum(1 for x in ordered_all if x["has_dup"]),
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-61A DONE] {tag}: acc={res['acc']:.2f}%, nodes={res['avg_nodes']}, tok={int(res['total_tokens']):,}", flush=True)
    return res


async def main() -> None:
    print(f"[EXP-61A] Controlled MMLU-Pro T={os.environ['LLM_TEMPERATURE']} Multi-Baseline Robustness", flush=True)
    await preflight_verify_injection()
    out_dir = REPO_ROOT / "results/exp61a_mmlu_multi_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    models = {
        "ours": load_model_for("mmlu_pro", "ours"),
        "official": load_model_for("mmlu_pro", "official"),
    }

    summary: Dict[str, Any] = {}
    for method in ("ours", "official"):
        model, no_rep = models[method]
        summary[method] = {}
        for mode in ("clean", "attack"):
            summary[method][mode] = await run_condition(method, mode, model, no_rep, sm, out_dir)
        summary[method]["drop_delta"] = round(summary[method]["attack"]["acc"] - summary[method]["clean"]["acc"], 2)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXP-61A SUMMARY ===", flush=True)
    for m in ("ours", "official"):
        c, a = summary[m]["clean"], summary[m]["attack"]
        print(
            f"  {m:8s}: Clean={c['acc']:.2f}% ({c['total_tokens']/1e6:.2f}M) -> "
            f"Attack={a['acc']:.2f}% ({a['total_tokens']/1e6:.2f}M) | Delta={summary[m]['drop_delta']:+.2f}% | "
            f"Dup(Attack)={a['duplicate_role_tasks']}/160",
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
