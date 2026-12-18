"""EXP-67: GTD (ACL 2026 Main, Guided Topology Diffusion) Full 5-Domain 996-Task Evaluation.

Faithfully reproduces official GTD (`diffusion_agent-main`, Jiang et al., ACL 2026 Main):
1. Phase 1: Collects 60 (graph, condition, node_features, utility, cost) samples per domain using
   6 static topologies (`fully_connected`, `chain`, `star`, `random_0..2`) on first 10 train tasks
   (official `--gtd-datagen-limit 10`, strictly within first 40 train tasks, 0 leakage).
2. Phase 2: Trains official `ProxyRewardModel` + `GTDFramework` (`ConditionalDiscreteGraphDiffusion`,
   `diffusion_num_timesteps=50`, `epochs=15`) locally on CPU (0 API calls).
3. Phase 3: Generates query-conditioned topologies via guided discrete graph diffusion
   (`use_guidance=True`, `num_candidates_per_step=5`, `macp_weights={'utility': 1.0, 'cost': -0.1}`),
   applies official cycle-free edge insertion, and evaluates all 5 Held-Out benchmarks (996 tasks)
   under identical `qwen-flash` (T=1.0, enable_thinking=false, max_tokens=1000, num_rounds=2),
   official `EvalPlus Strict Plus` (with `MBPP+ assert` fix), and aligned native `HotpotQAPromptSet`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.utils import dense_to_sparse

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["LLM_TEMPERATURE"] = "1.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = REPO_ROOT.parent.parent
GTD_ROOT = WORK_ROOT / "diffusion_agent-main"
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"

if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)
if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=False)
os.environ["LLM_TEMPERATURE"] = "1.0"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.graph.graph import TestGraph
from mas_framework.prompt.humaneval_prompt_set import ROLE_DESCRIPTION as CODE_ROLES
from mas_framework.prompt.mmlu_prompt_set import ROLE_DESCRIPTION as MMLU_ROLES
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph
from experiment.run_unified_5benchmarks import (
    HotpotQAPromptSet,
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)


def import_gtd_modules() -> Tuple[Any, Any]:
    """Import official GTD `GTDFramework` and `ProxyRewardModel` without shadowing HuggingFace `datasets`."""
    # Register synthetic package `GDesigner` and `GDesigner.gdt` pointing directly to diffusion_agent-main/GDesigner/gdt
    gdt_dir = GTD_ROOT / "GDesigner/gdt"
    pkg_root = types.ModuleType("GDesigner")
    pkg_root.__path__ = [str(GTD_ROOT / "GDesigner")]
    pkg_gdt = types.ModuleType("GDesigner.gdt")
    pkg_gdt.__path__ = [str(gdt_dir)]
    sys.modules["GDesigner"] = pkg_root
    sys.modules["GDesigner.gdt"] = pkg_gdt

    for mod_name in ("graph_transformer", "diffusion_model", "proxy_reward_model", "guided_generation", "gtd_framework"):
        spec = importlib.util.spec_from_file_location(f"GDesigner.gdt.{mod_name}", gdt_dir / f"{mod_name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"GDesigner.gdt.{mod_name}"] = mod
        spec.loader.exec_module(mod)

    return sys.modules["GDesigner.gdt.gtd_framework"].GTDFramework, sys.modules["GDesigner.gdt.proxy_reward_model"].ProxyRewardModel


GTDFramework, ProxyRewardModel = import_gtd_modules()

CODE_AGENT_ROLES = ["Project Manager", "Algorithm Designer", "Programming Expert", "Test Analyst", "Bug Fixer"]
QA_AGENT_ROLES = ["Knowlegable Expert", "Critic", "Mathematician", "Psychologist", "Historian"]


def domain_spec(benchmark: str) -> Dict[str, Any]:
    is_code = benchmark in ("humaneval_plus", "mbpp_plus")
    domain = "humaneval" if is_code else ("hotpotqa" if benchmark == "hotpotqa" else "mmlu")
    decision_method = "FinalWriteCode" if is_code else "FinalRefer"
    roles = CODE_AGENT_ROLES if is_code else QA_AGENT_ROLES
    role_desc = CODE_ROLES if is_code else MMLU_ROLES
    return {
        "is_code": is_code,
        "domain": domain,
        "decision_method": decision_method,
        "roles": roles,
        "role_desc": role_desc,
    }


def adj_to_acyclic_nx(adj: List[List[int]], roles: List[str], role_desc: Dict[str, str]) -> nx.DiGraph:
    """Convert N x N binary adjacency matrix into an acyclic nx.DiGraph using official GTD cycle-check order."""
    g = nx.DiGraph()
    n = len(roles)
    for i, r in enumerate(roles):
        g.add_node(i, role=r, description=role_desc.get(r, ""))
    for i in range(n):
        for j in range(n):
            if i != j and adj[i][j] > 0:
                if not nx.has_path(g, j, i):
                    g.add_edge(i, j)
    return g


def static_topologies(n: int, seed: int = 42) -> Dict[str, List[List[int]]]:
    rng = random.Random(seed)
    topos = {
        "fully_connected": [[1 if i != j else 0 for j in range(n)] for i in range(n)],
        "chain": [[1 if j == i + 1 else 0 for j in range(n)] for i in range(n)],
        "star": [[1 if i == 0 and j > 0 else 0 for j in range(n)] for i in range(n)],
    }
    for k in range(3):
        topos[f"random_{k}"] = [[rng.randint(0, 1) if i != j else 0 for j in range(n)] for i in range(n)]
    return topos


async def run_one_graph(benchmark: str, spec: Dict[str, Any], rec: Dict[str, Any], adj: List[List[int]], phase: str) -> Tuple[float, float, Dict[str, Any]]:
    if spec["domain"] == "hotpotqa":
        PromptSetRegistry.registry._registry["hotpotqa"] = HotpotQAPromptSet
    task_text = format_task(benchmark, rec)
    g = adj_to_acyclic_nx(adj, spec["roles"], spec["role_desc"])
    pyg = convert_to_pyg_graph(g, task_text)
    tg = TestGraph(
        domain=spec["domain"],
        llm_name="qwen-flash",
        decision_method=spec["decision_method"],
        pyg_data=pyg,
    )
    try:
        raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, 2), timeout=120)
        if isinstance(raw_ans, list):
            raw_ans = raw_ans[0] if raw_ans else ""
    except Exception:
        raw_ans = ""
    return grade_record(benchmark, rec, str(raw_ans), phase)


async def run_gtd_benchmark(benchmark: str, sm: SentenceTransformer, out_dir: Path) -> Dict[str, Any]:
    bdir = out_dir / benchmark
    bdir.mkdir(parents=True, exist_ok=True)
    meta_path = bdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-67] Skipping completed ({benchmark})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    spec = domain_spec(benchmark)
    roles = spec["roles"]
    n_nodes = len(roles)
    node_feats_np = np.array([sm.encode(spec["role_desc"].get(r, r)) for r in roles], dtype=np.float32)

    all_records, all_ids = load_benchmark(benchmark)
    train_subset = all_records[:10]  # Official GTD `--gtd-datagen-limit 10` (within first 40 train tasks)
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    # === PHASE 1: Collect 60 (graph, condition, node_features, utility, cost) samples ===
    dataset_path = bdir / "gtd_dataset.jsonl"
    train_tok_meta = bdir / "train_counters.json"
    if dataset_path.exists() and len(dataset_path.read_text(encoding="utf-8").splitlines()) >= 60:
        print(f"[EXP-67 {benchmark}] Phase 1 cached: {dataset_path}", flush=True)
        train_counters = json.loads(train_tok_meta.read_text(encoding="utf-8")) if train_tok_meta.exists() else {}
    else:
        print(f"[EXP-67 {benchmark}] Phase 1: Generating 60 GTD training pairs (10 train tasks x 6 topologies)...", flush=True)
        topos = static_topologies(n_nodes, seed=42)
        reset_counters()
        sem_p1 = asyncio.Semaphore(8)
        items: List[Dict[str, Any]] = []
        lock_p1 = asyncio.Lock()

        async def collect_one(i: int, rec: Dict[str, Any], tname: str, mat: List[List[int]]) -> None:
            task_text = format_task(benchmark, rec)
            cond_emb = sm.encode(task_text).astype(np.float32)
            async with sem_p1:
                acc, rew, _ = await run_one_graph(benchmark, spec, rec, mat, "train")
            util = float(rew) if benchmark == "hotpotqa" else float(acc)
            cost = float(sum(sum(row) for row in mat))
            dp = {
                "graph": mat,
                "condition": cond_emb.tolist(),
                "node_features": node_feats_np.tolist(),
                "performance": {"utility": util, "cost": cost},
            }
            async with lock_p1:
                items.append(dp)

        tasks_p1 = [collect_one(i, rec, tname, mat) for i, rec in enumerate(train_subset) for tname, mat in topos.items()]
        await asyncio.gather(*tasks_p1)
        train_counters = read_counters()
        train_tok_meta.write_text(json.dumps(train_counters, indent=2), encoding="utf-8")
        with dataset_path.open("w", encoding="utf-8") as f:
            for dp in items:
                f.write(json.dumps(dp) + "\n")
        print(f"[EXP-67 {benchmark}] Phase 1 done: {len(items)} pairs, train_tok={int(train_counters['total_tokens']):,}, elapsed={time.time()-t0:.1f}s", flush=True)

    # === PHASE 2: Train official ProxyRewardModel + GTDFramework on CPU (0 API) ===
    proxy_path = bdir / "proxy_model.pth"
    diff_path = bdir / "diffusion_model.pth"
    device = torch.device("cpu")

    proxy_model = ProxyRewardModel(
        task_cond_input_dim=384,
        node_feature_dim=384,
        condition_dim=128,
        gnn_hidden_dim=32,
        gnn_layers=2,
        mlp_hidden_dim=64,
        num_reward_components=2,
    ).to(device)
    proxy_model.reward_component_names = ["utility", "cost"]

    if proxy_path.exists() and diff_path.exists():
        print(f"[EXP-67 {benchmark}] Phase 2 cached: loading Proxy & Diffusion checkpoints.", flush=True)
        proxy_model.load_state_dict(torch.load(proxy_path, map_location=device, weights_only=True))
    else:
        print(f"[EXP-67 {benchmark}] Phase 2: Training ProxyRewardModel + Discrete Graph Diffusion (15 epochs, CPU)...", flush=True)
        proxy_data_list = []
        diff_A0, diff_nodes, diff_cond = [], [], []
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            adj_t = torch.tensor(item["graph"], dtype=torch.float32)
            edge_index, _ = dense_to_sparse(adj_t)
            rew = item["performance"]
            proxy_data_list.append(
                Data(
                    x=torch.tensor(item["node_features"], dtype=torch.float32),
                    edge_index=edge_index,
                    condition=torch.tensor(item["condition"], dtype=torch.float32).unsqueeze(0),
                    true_rewards=torch.tensor([rew["utility"], rew["cost"]], dtype=torch.float32).unsqueeze(0),
                )
            )
            diff_A0.append(item["graph"])
            diff_nodes.append(item["node_features"])
            diff_cond.append(item["condition"])

        pyg_loader = PyGDataLoader(proxy_data_list, batch_size=16, shuffle=True)
        opt_p = torch.optim.Adam(proxy_model.parameters(), lr=1e-3)
        crit = torch.nn.MSELoss()
        proxy_model.train()
        for _ in range(15):
            for batch in pyg_loader:
                opt_p.zero_grad()
                pred = proxy_model(batch)
                loss = crit(pred, batch.true_rewards)
                loss.backward()
                opt_p.step()
        torch.save(proxy_model.state_dict(), proxy_path)

        gtd_trainer = GTDFramework(
            task_cond_input_dim=384,
            node_feature_dim=384,
            condition_dim=128,
            time_embed_dim=128,
            gt_num_layers=2,
            gt_num_heads=2,
            diffusion_num_timesteps=50,
            device=device,
        )
        diff_ds = TensorDataset(
            torch.tensor(diff_A0, dtype=torch.float32),
            torch.tensor(diff_nodes, dtype=torch.float32),
            torch.tensor(diff_cond, dtype=torch.float32),
        )
        diff_loader = DataLoader(diff_ds, batch_size=16, shuffle=True)
        gtd_trainer.train_diffusion_model(dataloader=diff_loader, epochs=15, learning_rate=1e-4)
        torch.save(gtd_trainer.diffusion_model.state_dict(), diff_path)
        print(f"[EXP-67 {benchmark}] Phase 2 CPU training done in {time.time()-t0:.1f}s.", flush=True)

    # === PHASE 3: Guided Graph Diffusion Inference on Held-Out (996 total) ===
    proxy_model.eval()
    gtd = GTDFramework(
        task_cond_input_dim=384,
        node_feature_dim=384,
        condition_dim=128,
        time_embed_dim=128,
        gt_num_layers=2,
        gt_num_heads=2,
        diffusion_num_timesteps=50,
        proxy_reward_model=proxy_model,
        macp_weights={"utility": 1.0, "cost": -0.1},
        num_candidates_per_step=5,
        device=device,
    )
    gtd.diffusion_model.load_state_dict(torch.load(diff_path, map_location=device, weights_only=True))
    gtd.diffusion_model.eval()

    node_feats_t = torch.tensor(node_feats_np, dtype=torch.float32).unsqueeze(0).to(device)
    torch.manual_seed(42)
    gen_adjs: Dict[str, Tuple[List[List[int]], int]] = {}
    t_gen = time.time()
    for i, rec in enumerate(eval_data):
        tid = str(rec.get("task_id", rec.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + i}")))
        cond_t = torch.tensor(sm.encode(format_task(benchmark, rec)), dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = gtd.generate_graphs(
                num_graphs=1,
                num_nodes=n_nodes,
                node_features=node_feats_t,
                task_condition=cond_t,
                use_guidance=True,
            )
        adj_mat = (probs.squeeze(0) > 0.5).int().cpu().tolist()
        g_acyclic = adj_to_acyclic_nx(adj_mat, roles, spec["role_desc"])
        gen_adjs[tid] = (adj_mat, g_acyclic.number_of_edges())
    print(
        f"[EXP-67 {benchmark}] Phase 3 diffusion generated {len(gen_adjs)} graphs in {time.time()-t_gen:.1f}s "
        f"(avg_edges={np.mean([v[1] for v in gen_adjs.values()]):.2f})",
        flush=True,
    )

    ckpt_path = bdir / "per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for obj in json.loads(ckpt_path.read_text(encoding="utf-8")):
            existing[obj["task_id"]] = obj
        print(f"[EXP-67 {benchmark} eval] Resuming {len(existing)}/{len(eval_data)}", flush=True)

    reset_counters()
    t_eval = time.time()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = str(rec.get("task_id", rec.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + i}")))
        if tid in existing:
            return
        adj_mat, n_edges = gen_adjs[tid]
        async with sem:
            acc, rew, meta = await run_one_graph(benchmark, spec, rec, adj_mat, "eval")
        row = {
            "task_id": tid,
            "acc": float(acc),
            "reward": float(rew),
            "num_nodes": n_nodes,
            "num_edges": n_edges,
            "gold": meta.get("Gold", ""),
            "pred": meta.get("Pred", ""),
            "solution": meta.get("EvalPlusSolution", ""),
        }
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(eval_data):
                ordered = [
                    existing[str(r.get("task_id", r.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}")))]
                    for idx, r in enumerate(eval_data)
                    if str(r.get("task_id", r.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}"))) in existing
                ]
                ckpt_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                c_now = read_counters()
                print(
                    f"[EXP-67 {benchmark} eval] Done: {done_cnt}/{len(eval_data)} | "
                    f"cur_acc={np.mean([x['acc'] for x in ordered]) * 100:.2f}% | "
                    f"cur_rew={np.mean([x['reward'] for x in ordered]) * 100:.2f}% | "
                    f"eval_tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t_eval:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    eval_counters = read_counters()
    ordered_all = [
        existing[str(r.get("task_id", r.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}")))]
        for idx, r in enumerate(eval_data)
    ]
    ckpt_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")

    res: Dict[str, Any] = {
        "benchmark": benchmark,
        "method": "GTD (ACL'26 Main)",
        "total_heldout": len(ordered_all),
        "raw_acc": round(float(np.mean([x["acc"] for x in ordered_all])) * 100.0, 2),
        "reward_f1": round(float(np.mean([x["reward"] for x in ordered_all])) * 100.0, 2),
        "avg_nodes": float(n_nodes),
        "avg_edges": round(float(np.mean([x["num_edges"] for x in ordered_all])), 2),
        "train_tokens": float(train_counters.get("total_tokens", 0)),
        "train_api_calls": float(train_counters.get("api_calls", 0)),
        **eval_counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    if spec["is_code"]:
        ds_name = "humaneval" if benchmark == "humaneval_plus" else "mbpp"
        sol_map = {x["task_id"]: x["solution"] for x in ordered_all}
        samples_path = bdir / f"{benchmark}_samples.jsonl"
        with samples_path.open("w", encoding="utf-8") as sf:
            for tid in all_ids:
                sf.write(json.dumps({"task_id": tid, "solution": sol_map.get(tid, "pass")}, ensure_ascii=False) + "\n")
        cmd = [sys.executable, "-m", "evalplus.evaluate", "--dataset", ds_name, "--samples", str(samples_path)]
        subprocess.run(cmd, check=True)
        eval_res_path = bdir / f"{benchmark}_samples_eval_results.json"
        if not eval_res_path.exists():
            eval_res_path = list(bdir.glob("*eval_results.json"))[0]
        ev = json.loads(eval_res_path.read_text(encoding="utf-8"))["eval"]
        held_ids = [x["task_id"] for x in ordered_all]
        base_pass = sum(1 for t in held_ids if ev[t] and ev[t][0]["base_status"] == "pass")
        plus_pass = sum(1 for t in held_ids if ev[t] and ev[t][0]["base_status"] == "pass" and ev[t][0]["plus_status"] == "pass")
        res["base_pass"] = base_pass
        res["base_acc"] = round(base_pass / len(held_ids) * 100.0, 2)
        res["plus_pass"] = plus_pass
        res["plus_acc"] = round(plus_pass / len(held_ids) * 100.0, 2)

    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-67 DONE] {benchmark}: {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


async def main() -> None:
    out_dir = REPO_ROOT / "results/exp67_gtd_5domains"
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    summary = {}
    for b in ("humaneval_plus", "mmlu_pro", "mbpp_plus", "aqua", "hotpotqa"):
        summary[b] = await run_gtd_benchmark(b, sm, out_dir)
    (out_dir / "summary_5domains.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXP-67 GTD (ACL'26 Main) FULL 5-DOMAIN SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
