#!/usr/bin/env python3
"""
EXP-75: Native ARG-Designer 3-Seed Retrain & Evaluation on HumanEval+ (seed=43, 44, K=2)
to mirror Work 1 Table 5 (3-Seed stability + Cluster Bootstrap significance vs. OrthoDAG).
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.graph.graph import TestGraph
from experiment.args import Args
from experiment import process_dataset as gdata
from experiment.model import ARGDesigner
from experiment.train_ARGDesigner import train as train_arg_model
from experiment.run_exp33_evalplus_strict import run_evalplus_cli
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    load_benchmark,
    prepend_prompt_imports,
    read_counters,
    reset_counters,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_he_code(raw: str, rec: Dict[str, Any]) -> str:
    text = str(raw or "")
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1].strip() if blocks else text.strip()
    if rec.get("entry_point") and f"def {rec['entry_point']}" not in code:
        return rec["prompt"] + "\n" + code
    return prepend_prompt_imports(rec["prompt"], code)


def train_native_arg_for_seed(seed: int, model_dir: Path) -> ARGDesigner:
    cold_dir = REPO_ROOT / "results/exp01_recheck/humaneval_plus_orig/argdesigner_work_humaneval_plus_seed42/cold_start"
    model_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(seed)

    pretrain_args = Args().update_args()
    pretrain_args.device = "cpu"
    pretrain_args.epochs = 40
    pretrain_args.lr = 1e-4
    pretrain_args.batch_size = 8
    pretrain_args.num_workers = 0
    pretrain_args.seed = seed
    pretrain_args.dataset = "humaneval"
    pretrain_args.dataset_name = "humaneval"
    pretrain_args.pretrain = True
    pretrain_args.model_name = "best_model.pth"
    pretrain_args.data_dir = str(cold_dir)
    pretrain_args.experiment_path = str(model_dir)

    graph_dataset, _ = gdata.load_graph_dataset(pretrain_args)
    role_to_id = graph_dataset.role_to_id
    id_to_role = graph_dataset.id_to_role
    pretrain_args.role_mapping = role_to_id
    pretrain_args.id_to_role = id_to_role
    pretrain_args.START_TOKEN_ID = len(role_to_id)
    pretrain_args.END_TOKEN_ID = len(role_to_id) + 1
    data_stats = gdata.get_data_statistics(graph_dataset.graph_list)
    data_stats["num_node_labels"] = len(role_to_id) + 2
    data_stats["num_edge_labels"] = 1

    all_graphs = list(graph_dataset)
    rng = random.Random(seed)
    rng.shuffle(all_graphs)
    split = max(1, int(len(all_graphs) * 0.9))
    tr_graphs = all_graphs[:split]
    va_graphs = all_graphs[split:] if split < len(all_graphs) else all_graphs[: max(1, len(all_graphs) // 5)]
    dl_tr = torch.utils.data.DataLoader(
        gdata.GraphListDataset(tr_graphs, pretrain_args),
        batch_size=pretrain_args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        collate_fn=lambda x: x,
    )
    dl_va = torch.utils.data.DataLoader(
        gdata.GraphListDataset(va_graphs, pretrain_args),
        batch_size=pretrain_args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=lambda x: x,
    )

    best_ckpt = model_dir / "best_model.pth"
    model = ARGDesigner(pretrain_args, data_stats).to("cpu")
    if not best_ckpt.exists():
        print(f"[EXP-75 seed={seed}] Training native ARGDesigner on CPU (40 epochs)...", flush=True)
        train_arg_model(pretrain_args, model, dl_tr, dl_va)
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


async def eval_seed(seed: int, sm: SentenceTransformer, out_dir: Path) -> Dict[str, Any]:
    sdir = out_dir / f"seed{seed}"
    sdir.mkdir(parents=True, exist_ok=True)
    meta_path = sdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-75] Skipping completed seed={seed}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    samples_path = sdir / "humaneval_plus_samples.jsonl"
    stats_path = sdir / "meta_per_task.json"

    existing: Dict[str, Dict[str, Any]] = {}
    if samples_path.exists():
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[obj["task_id"]] = obj
        print(f"[EXP-75 seed={seed}] Resuming {len(existing)}/124", flush=True)

    meta_map: Dict[str, Dict[str, Any]] = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    cfg = get_domain_config("humaneval_plus")
    all_records, _ = load_benchmark("humaneval_plus")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    model = train_native_arg_for_seed(seed, sdir / "model")
    set_all_seeds(seed)
    sampled_graphs: Dict[str, Any] = {}
    for rec in eval_data:
        tid = rec["task_id"]
        task_text = format_task("humaneval_plus", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(
            num_samples=1,
            batch_size=1,
            task_embedding=emb,
            question_id=tid,
            no_repeat_roles=False,
        )[0]
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        sampled_graphs[tid] = (g, task_text, len(nodes), roles, len(roles) != len(set(roles)))

    reset_counters()
    sem = asyncio.Semaphore(6)
    lock = asyncio.Lock()
    pending = [r for r in eval_data if r["task_id"] not in existing]
    print(f"[EXP-75 seed={seed}] Evaluating {len(pending)} pending HumanEval+ tasks (K=2, qwen-flash, T=1.0)...", flush=True)

    async def solve_one(rec: Dict[str, Any]) -> None:
        tid = rec["task_id"]
        g, task_text, n_nodes, roles, has_dup = sampled_graphs[tid]
        async with sem:
            try:
                pyg_data = convert_to_pyg_graph(g, task_text)
                tg = TestGraph(
                    domain=cfg["domain"],
                    llm_name="qwen-flash",
                    decision_method=cfg["decision_method"],
                    pyg_data=pyg_data,
                )
                raw = await asyncio.wait_for(tg.arun({"task": task_text}, 2), timeout=120)
                if isinstance(raw, list):
                    raw = raw[0] if raw else ""
                sol = extract_he_code(str(raw), rec)
            except Exception as e:
                print(f"[EXP-75 seed={seed} WARN] {tid}: {e}", flush=True)
                sol = rec["prompt"] + "\n    pass\n"

            async with lock:
                existing[tid] = {"task_id": tid, "solution": sol}
                meta_map[tid] = {"num_nodes": n_nodes, "roles": roles, "has_dup": has_dup}
                if len(existing) % 15 == 0 or len(existing) == len(eval_data):
                    samples_path.write_text(
                        "\n".join(json.dumps(existing[r["task_id"]], ensure_ascii=False) for r in eval_data if r["task_id"] in existing) + "\n",
                        encoding="utf-8",
                    )
                    stats_path.write_text(json.dumps(meta_map, indent=2, ensure_ascii=False), encoding="utf-8")
                    c = read_counters()
                    print(f"[EXP-75 seed={seed}] {len(existing)}/124 | tok={int(c['total_tokens']):,} | api={int(c['api_calls'])} | {time.time()-t0:.1f}s", flush=True)

    await asyncio.gather(*(solve_one(r) for r in pending))
    samples_path.write_text(
        "\n".join(json.dumps(existing[r["task_id"]], ensure_ascii=False) for r in eval_data) + "\n",
        encoding="utf-8",
    )
    stats_path.write_text(json.dumps(meta_map, indent=2, ensure_ascii=False), encoding="utf-8")
    tok_stats = read_counters()

    print(f"[EXP-75 seed={seed}] Running official evalplus.evaluate...", flush=True)
    ep_res = run_evalplus_cli("humaneval", samples_path)
    held_ids = [r["task_id"] for r in eval_data]
    avg_nodes = float(np.mean([meta_map[tid]["num_nodes"] for tid in held_ids]))
    dup_cnt = sum(1 for tid in held_ids if meta_map[tid]["has_dup"])

    summary = {
        "seed": seed,
        "method": "ARG-Designer (native, K=2)",
        "benchmark": "humaneval_plus",
        "llm_name": "qwen-flash",
        "total_heldout": 124,
        **ep_res,
        "avg_nodes": round(avg_nodes, 2),
        "duplicate_role_tasks": dup_cnt,
        **tok_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-75 seed={seed}] DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"
    out_dir = REPO_ROOT / "results/exp75_arg_3seed"
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    res = {}
    for seed in (43, 44):
        res[f"seed{seed}"] = await eval_seed(seed, sm, out_dir)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXP-75 SUMMARY ===", flush=True)
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
