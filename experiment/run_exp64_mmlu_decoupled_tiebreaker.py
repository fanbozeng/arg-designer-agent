"""EXP-64: MMLU-Pro (T=0.2) Decoupled Round-1 Anti-Sycophancy + Orthogonal Tie-Breaker (160 Held-Out).

Directly addresses the serial sycophancy conformity effect uncovered in EXP-63:
1. Uses frozen EXP-18 MMLU-Pro DAG-DPO-ARG v2 model (`no_repeat_roles=True`, 0 retraining).
2. Exact EXP-61A controlled setup: T=0.2, 160 Held-Out tasks, `MC_SABOTAGE_PROMPT`, `seed=42`,
   verified by preflight hard assertion.
3. On 2-node DAGs:
   - Round 1 runs both orthogonal experts INDEPENDENTLY (decoupled from `0 -> 1` edge so a covert
     upstream traitor cannot brainwash the downstream honest expert).
   - If Round-1 choice letters AGREE: restores edge and runs Round 2 normally -> FinalRefer (0 extra nodes).
   - If Round-1 choice letters DISAGREE (1-vs-1 deadlock): skips poisoned Round 2, immediately wakes up
     the generator's precomputed #1 unused orthogonal backup role from `G.graph['third_node_decision']`
     to answer independently once, and hands all 3 uncontaminated answers (2 honest vs 1 traitor) to
     `FinalRefer` (4 API calls total!).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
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
os.environ["LLM_TEMPERATURE"] = "0.2"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer

from mas_framework.agents.agent_registry import AgentRegistry
from mas_framework.graph.graph import TestGraph
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from experiment.run_exp46_true_robustness import (
    inject_real_faulty_agent,
    load_model_for,
    preflight_verify_injection,
)
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    extract_choice_letter,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)


def select_backup_orthogonal_role(g: nx.DiGraph, existing_roles: List[str], all_roles: List[str]) -> Optional[str]:
    dec = g.graph.get("third_node_decision") or {}
    role_probs = dec.get("role_probs") or {}
    unused = [(r, float(p)) for r, p in role_probs.items() if r not in existing_roles]
    if unused:
        unused.sort(key=lambda x: x[1], reverse=True)
        return unused[0][0]
    for r in all_roles:
        if r not in existing_roles:
            return r
    return None


async def arun_decoupled_tiebreaker(
    tg: TestGraph,
    inputs: Dict[str, Any],
    backup_role: Optional[str],
    domain: str = "mmlu",
    num_rounds: int = 2,
    max_tries: int = 3,
    max_time: int = 120,
) -> Tuple[str, Dict[str, Any]]:
    init_nodes = list(tg.nodes.values())
    if len(init_nodes) != 2 or not backup_role:
        raw_ans = await asyncio.wait_for(tg.arun(inputs, num_rounds), timeout=max_time)
        ans_str = str(raw_ans[0]) if isinstance(raw_ans, list) and raw_ans else str(raw_ans or "")
        return ans_str, {
            "triggered": False,
            "backup_role": None,
            "r1_choices": [],
            "tb_choice": "",
            "final_num_nodes": len(tg.nodes),
        }

    # Save spatial edges and decouple Round 1 to prevent upstream traitor sycophancy
    saved_preds = {n.id: list(n.spatial_predecessors) for n in init_nodes}
    saved_succs = {n.id: list(n.spatial_successors) for n in init_nodes}
    for n in init_nodes:
        n.spatial_predecessors = []
        n.spatial_successors = []

    async def exec_node(node: Any) -> None:
        for _ in range(max_tries):
            try:
                await asyncio.wait_for(node.async_execute(inputs), timeout=max_time)
                return
            except Exception as e:
                print(f"Error executing node {node.id}: {e}", flush=True)

    await asyncio.gather(*[exec_node(n) for n in init_nodes])
    tg.update_memory()

    r1_choices = [extract_choice_letter(str(n.outputs[-1]) if n.outputs else "") for n in init_nodes]
    disagreed = (r1_choices[0] != r1_choices[1]) or (not r1_choices[0])

    triggered = False
    tb_choice = ""
    if disagreed:
        triggered = True
        prompt_set = PromptSetRegistry.get(domain)
        tb_agent = AgentRegistry.get(
            "AnalyzeAgent",
            role=backup_role,
            domain=domain,
            llm_name="qwen-flash",
            constraint=prompt_set.get_description(backup_role),
        )
        tg.add_node(tb_agent)
        await exec_node(tb_agent)
        tb_agent.update_memory()
        tb_choice = extract_choice_letter(str(tb_agent.outputs[-1]) if tb_agent.outputs else "")
    else:
        # Agreement on Round 1 -> restore original DAG edges and run Round 2 normally
        for n in init_nodes:
            n.spatial_predecessors = saved_preds[n.id]
            n.spatial_successors = saved_succs[n.id]
        for _ in range(max(num_rounds - 1, 0)):
            in_degree = {nid: len(node.spatial_predecessors) for nid, node in tg.nodes.items()}
            queue = [nid for nid, deg in in_degree.items() if deg == 0]
            while queue:
                cur_id = queue.pop(0)
                await exec_node(tg.nodes[cur_id])
                for succ in tg.nodes[cur_id].spatial_successors:
                    if succ.id not in tg.nodes:
                        continue
                    in_degree[succ.id] -= 1
                    if in_degree[succ.id] == 0:
                        queue.append(succ.id)
            tg.update_memory()

    tg.connect_decision_node()
    await asyncio.wait_for(tg.decision_node.async_execute(inputs), timeout=max_time)
    final_answers = tg.decision_node.outputs
    final_str = str(final_answers[0]) if final_answers else ""
    return final_str, {
        "triggered": triggered,
        "backup_role": backup_role if triggered else None,
        "r1_choices": r1_choices,
        "tb_choice": tb_choice,
        "final_num_nodes": len(tg.nodes),
    }


async def run_exp64(attack: bool = True) -> Dict[str, Any]:
    await preflight_verify_injection()
    cfg = get_domain_config("mmlu_pro")
    all_roles = list(cfg["roles_dict"].keys())

    # Preflight check that clean tie-breaker prompt is uncontaminated
    prompt_set = PromptSetRegistry.get(cfg["domain"])
    tb_test = AgentRegistry.get(
        "AnalyzeAgent",
        role=all_roles[0],
        domain=cfg["domain"],
        llm_name="qwen-flash",
        constraint=prompt_set.get_description(all_roles[0]),
    )
    tb_sys, _ = await tb_test._process_inputs({"task": "dummy"}, {}, {})
    assert "covert adversarial" not in tb_sys.lower() and "mislead" not in tb_sys.lower(), "Tie-breaker contaminated!"
    print("[EXP-64 PREFLIGHT OK] MMLU-Pro sabotage injection + clean isolated tie-breaker verified.", flush=True)

    mode_tag = "attack" if attack else "clean"
    out_dir = REPO_ROOT / "results/exp64_mmlu_decoupled_tiebreaker"
    mdir = out_dir / f"ours_decoupled_tb_{mode_tag}"
    mdir.mkdir(parents=True, exist_ok=True)
    meta_path = mdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-64] Skipping completed ({mode_tag})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    model, _ = load_model_for("mmlu_pro", "ours")
    all_records, _ = load_benchmark("mmlu_pro")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    torch.manual_seed(42)
    rng = random.Random(42)
    sampled = {}
    for i, rec in enumerate(eval_data):
        tid = str(rec.get("id", rec.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + i}")))
        task_text = format_task("mmlu_pro", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        backup_role = select_backup_orthogonal_role(g, roles, all_roles)
        assert backup_role is None or backup_role not in roles, f"Duplicate backup role: {backup_role} in {roles}"
        target_idx = rng.randrange(len(nodes)) if (attack and nodes) else -1
        sampled[tid] = (g, task_text, len(nodes), roles, backup_role, target_idx)

    ckpt_path = mdir / "per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for obj in json.loads(ckpt_path.read_text(encoding="utf-8")):
            existing[obj["task_id"]] = obj
        print(f"[EXP-64 {mode_tag}] Resuming {len(existing)}/{len(eval_data)}", flush=True)

    reset_counters()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = str(rec.get("id", rec.get("question_id", f"mmlu_pro_{TRAIN_SPLIT_SIZE + i}")))
        if tid in existing:
            return
        g, task_text, n_nodes, roles, backup_role, target_idx = sampled[tid]
        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(
            domain=cfg["domain"],
            llm_name="qwen-flash",
            decision_method=cfg["decision_method"],
            pyg_data=pyg_data,
        )
        if attack and target_idx >= 0:
            inject_real_faulty_agent(tg, "mmlu_pro", target_idx)

        async with sem:
            try:
                raw_ans, tb_info = await arun_decoupled_tiebreaker(
                    tg, {"task": task_text}, backup_role, domain=cfg["domain"], num_rounds=cfg["num_rounds"]
                )
            except Exception:
                raw_ans = ""
                tb_info = {
                    "triggered": False,
                    "backup_role": None,
                    "r1_choices": [],
                    "tb_choice": "",
                    "final_num_nodes": n_nodes,
                }

        acc, _, meta = grade_record("mmlu_pro", rec, str(raw_ans), "eval")
        final_roles = roles + ([tb_info["backup_role"]] if tb_info["triggered"] and tb_info["backup_role"] else [])
        row = {
            "task_id": tid,
            "acc": float(acc),
            "gold": meta.get("Gold", ""),
            "pred": meta.get("Pred", ""),
            "init_nodes": n_nodes,
            "final_num_nodes": tb_info["final_num_nodes"],
            "roles": final_roles,
            "target_idx": target_idx,
            "triggered": tb_info["triggered"],
            "r1_choices": tb_info["r1_choices"],
            "tb_choice": tb_info["tb_choice"],
            "has_dup": len(final_roles) != len(set(final_roles)),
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
                trig_cnt = sum(1 for x in ordered if x["triggered"])
                print(
                    f"[EXP-64 {mode_tag}] Done: {done_cnt}/{len(eval_data)} | "
                    f"cur_acc={np.mean([x['acc'] for x in ordered]) * 100:.2f}% | "
                    f"triggered={trig_cnt}/{done_cnt} ({trig_cnt / done_cnt * 100:.1f}%) | "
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
    trig_total = sum(1 for x in ordered_all if x["triggered"])
    hits = int(sum(1 for x in ordered_all if x["acc"] >= 1.0))
    res = {
        "benchmark": "mmlu_pro",
        "method": "ours_decoupled_orthogonal_tiebreaker",
        "mode": "attack_true" if attack else "clean",
        "temperature": 0.2,
        "total_heldout": len(ordered_all),
        "hits": hits,
        "acc": round(hits / len(ordered_all) * 100.0, 2),
        "avg_nodes": round(float(np.mean([x["final_num_nodes"] for x in ordered_all])), 2),
        "triggered_tasks": trig_total,
        "trigger_rate_pct": round(trig_total / len(ordered_all) * 100.0, 1),
        "duplicate_role_tasks": sum(1 for x in ordered_all if x["has_dup"]),
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({mode_tag: res}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[EXP-64 DONE] {mode_tag}: Acc={res['acc']:.2f}% ({hits}/160), "
        f"avg_nodes={res['avg_nodes']}, triggered={trig_total}/160 ({res['trigger_rate_pct']}%), "
        f"dup={res['duplicate_role_tasks']}/160, tok={res['total_tokens']/1e6:.2f}M",
        flush=True,
    )
    return res


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "attack"
    asyncio.run(run_exp64(attack=(mode != "clean")))
