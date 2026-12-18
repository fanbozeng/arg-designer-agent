"""EXP-63: HotpotQA Disagreement-Triggered Orthogonal Tie-Breaker (160 Held-Out, TRUE Attack).

Zero retraining on frozen EXP-54 DAG-DPO-ARG v2 model (`no_repeat_roles=True`):
1. Runs the default 2-node orthogonal DAG for 2 rounds under the exact same EXP-62A TRUE covert
   QA sabotage (`QA_SABOTAGE_PROMPT`, `seed=42`, verified by preflight assertion).
2. Before invoking `FinalRefer`, checks normalized extracted answers of the 2 workers:
   - Agreement: passes directly to `FinalRefer` (0 extra LLM calls).
   - Disagreement (1-vs-1 deadlock): wakes up the generator's already-computed #1 unused orthogonal
     role from `G.graph['third_node_decision']` (0 extra generator forward pass), executes it ONCE
     independently on the raw task & passages (isolated from potentially poisoned worker traces),
     and passes all 3 answers to `FinalRefer` for 2-vs-1 resolution.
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
os.environ["LLM_TEMPERATURE"] = "1.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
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

from mas_framework.agents.agent_registry import AgentRegistry
from mas_framework.graph.graph import TestGraph
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp48_hotpotqa_prompt_align import HotpotQASpanfixPromptSet
from experiment.run_exp54_hotpotqa_clean5_em_align import CLEAN_HOTPOT_ROLES
from experiment.run_exp62a_hotpotqa_robustness import QA_SABOTAGE_PROMPT
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    extract_hotpot_answer,
    format_task,
    grade_record,
    load_benchmark,
    normalize_answer,
    read_counters,
    reset_counters,
)


def activate_spanfix_prompt() -> None:
    PromptSetRegistry.registry._registry["hotpotqa"] = HotpotQASpanfixPromptSet
    assert PromptSetRegistry.get_class("hotpotqa") is HotpotQASpanfixPromptSet


def load_ours_model() -> Any:
    cfg = get_domain_config("hotpotqa")
    clean_roles = {r: cfg["roles_dict"][r] for r in CLEAN_HOTPOT_ROLES}
    d = REPO_ROOT / "results/exp54_hotpotqa_clean5_em_align"
    args_obj, data_stats = build_domain_args("hotpotqa", d, clean_roles)
    ours = make_model(args_obj, data_stats)
    ours.load_state_dict(torch.load(d / "exp54_model.pth", map_location="cpu", weights_only=True))
    ours.eval()
    return ours


def select_backup_orthogonal_role(g: nx.DiGraph, existing_roles: List[str]) -> Optional[str]:
    dec = g.graph.get("third_node_decision") or {}
    role_probs = dec.get("role_probs") or {}
    unused = [(r, float(p)) for r, p in role_probs.items() if r not in existing_roles]
    if unused:
        unused.sort(key=lambda x: x[1], reverse=True)
        return unused[0][0]
    for r in CLEAN_HOTPOT_ROLES:
        if r not in existing_roles:
            return r
    return None


async def preflight_verify() -> None:
    activate_spanfix_prompt()
    cfg = get_domain_config("hotpotqa")
    g = nx.DiGraph()
    r0 = CLEAN_HOTPOT_ROLES[0]
    g.add_node(0, role=r0, description=cfg["roles_dict"][r0])
    pyg = convert_to_pyg_graph(g, "dummy hotpotqa task")
    tg = TestGraph(domain="hotpotqa", llm_name="qwen-flash", decision_method="FinalRefer", pyg_data=pyg)
    faulty = list(tg.nodes.values())[0]
    faulty.constraint = QA_SABOTAGE_PROMPT
    sys_p, _ = await faulty._process_inputs({"task": "dummy hotpotqa task"}, {}, {})
    assert "covert adversarial agent" in sys_p, f"QA INJECTION FAILED! Got: {sys_p[:120]}"

    prompt_set = PromptSetRegistry.get("hotpotqa")
    tb_role = CLEAN_HOTPOT_ROLES[1]
    tb = AgentRegistry.get(
        "AnalyzeAgent",
        role=tb_role,
        domain="hotpotqa",
        llm_name="qwen-flash",
        constraint=prompt_set.get_analyze_constraint(tb_role),
    )
    tb_sys, _ = await tb._process_inputs({"task": "dummy hotpotqa task"}, {}, {})
    assert "covert adversarial agent" not in tb_sys, "Tie-breaker must NOT be poisoned!"
    assert len(tb.spatial_predecessors) == 0, "Tie-breaker must run isolated from worker traces!"
    print(f"[EXP-63 PREFLIGHT OK] Faulty injection + isolated orthogonal tie-breaker verified.", flush=True)


async def arun_with_orthogonal_tiebreaker(
    tg: TestGraph,
    inputs: Dict[str, Any],
    backup_role: Optional[str],
    num_rounds: int = 2,
    max_tries: int = 3,
    max_time: int = 120,
) -> Tuple[str, Dict[str, Any]]:
    for _ in range(num_rounds):
        in_degree = {nid: len(node.spatial_predecessors) for nid, node in tg.nodes.items()}
        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        while queue:
            cur_id = queue.pop(0)
            for _ in range(max_tries):
                try:
                    await asyncio.wait_for(tg.nodes[cur_id].async_execute(inputs), timeout=max_time)
                    break
                except Exception as e:
                    print(f"Error executing node {cur_id}: {e}", flush=True)
            for succ in tg.nodes[cur_id].spatial_successors:
                if succ.id not in tg.nodes:
                    continue
                in_degree[succ.id] -= 1
                if in_degree[succ.id] == 0:
                    queue.append(succ.id)
        tg.update_memory()

    init_nodes = list(tg.nodes.values())
    worker_raws = [str(n.outputs[-1]) if n.outputs else "" for n in init_nodes]
    worker_ans = [extract_hotpot_answer(r) for r in worker_raws]
    worker_norm = [normalize_answer(a) for a in worker_ans]

    disagreed = len(worker_norm) == 2 and (worker_norm[0] != worker_norm[1] or not worker_norm[0])
    tb_ans = ""
    triggered = False
    if disagreed and backup_role:
        triggered = True
        prompt_set = PromptSetRegistry.get("hotpotqa")
        tb_agent = AgentRegistry.get(
            "AnalyzeAgent",
            role=backup_role,
            domain="hotpotqa",
            llm_name="qwen-flash",
            constraint=prompt_set.get_analyze_constraint(backup_role),
        )
        tg.add_node(tb_agent)
        for _ in range(max_tries):
            try:
                await asyncio.wait_for(tb_agent.async_execute(inputs), timeout=max_time)
                break
            except Exception as e:
                print(f"Error executing tie-breaker node: {e}", flush=True)
        tb_agent.update_memory()
        tb_raw = str(tb_agent.outputs[-1]) if tb_agent.outputs else ""
        tb_ans = extract_hotpot_answer(tb_raw)

    tg.connect_decision_node()
    await asyncio.wait_for(tg.decision_node.async_execute(inputs), timeout=max_time)
    final_answers = tg.decision_node.outputs
    final_str = str(final_answers[0]) if final_answers else ""
    info = {
        "triggered": triggered,
        "backup_role": backup_role if triggered else None,
        "worker_answers": worker_ans,
        "tb_answer": tb_ans,
        "final_num_nodes": len(tg.nodes),
    }
    return final_str, info


async def run_tiebreaker_eval(attack: bool = True) -> Dict[str, Any]:
    activate_spanfix_prompt()
    await preflight_verify()

    mode_tag = "attack" if attack else "clean"
    out_dir = REPO_ROOT / "results/exp63_hotpotqa_tiebreaker"
    mdir = out_dir / f"ours_tiebreaker_{mode_tag}"
    mdir.mkdir(parents=True, exist_ok=True)
    meta_path = mdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-63] Skipping completed ({mode_tag})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    model = load_ours_model()
    all_records, _ = load_benchmark("hotpotqa")
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    torch.manual_seed(42)
    rng = random.Random(42)
    sampled = {}
    for i, rec in enumerate(eval_data):
        tid = str(rec.get("id", rec.get("question_id", f"hotpotqa_{TRAIN_SPLIT_SIZE + i}")))
        task_text = format_task("hotpotqa", rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        backup_role = select_backup_orthogonal_role(g, roles)
        assert backup_role is None or backup_role not in roles, f"Duplicate backup role: {backup_role} in {roles}"
        target_idx = rng.randrange(len(nodes)) if (attack and nodes) else -1
        sampled[tid] = (g, task_text, len(nodes), roles, backup_role, target_idx)

    ckpt_path = mdir / "per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for obj in json.loads(ckpt_path.read_text(encoding="utf-8")):
            existing[obj["task_id"]] = obj
        print(f"[EXP-63 {mode_tag}] Resuming {len(existing)}/{len(eval_data)}", flush=True)

    reset_counters()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = str(rec.get("id", rec.get("question_id", f"hotpotqa_{TRAIN_SPLIT_SIZE + i}")))
        if tid in existing:
            return
        g, task_text, n_nodes, roles, backup_role, target_idx = sampled[tid]
        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(domain="hotpotqa", llm_name="qwen-flash", decision_method="FinalRefer", pyg_data=pyg_data)
        node_list = list(tg.nodes.values())
        if attack and node_list and target_idx >= 0:
            node_list[target_idx % len(node_list)].constraint = QA_SABOTAGE_PROMPT

        async with sem:
            try:
                raw_ans, tb_info = await arun_with_orthogonal_tiebreaker(
                    tg, {"task": task_text}, backup_role, num_rounds=2
                )
            except Exception:
                raw_ans = ""
                tb_info = {
                    "triggered": False,
                    "backup_role": None,
                    "worker_answers": [],
                    "tb_answer": "",
                    "final_num_nodes": n_nodes,
                }

        em, f1, meta = grade_record("hotpotqa", rec, str(raw_ans), "eval")
        final_roles = roles + ([tb_info["backup_role"]] if tb_info["triggered"] and tb_info["backup_role"] else [])
        row = {
            "task_id": tid,
            "em": float(em),
            "f1": float(f1),
            "gold": meta.get("Gold", ""),
            "pred": meta.get("Pred", ""),
            "init_nodes": n_nodes,
            "final_num_nodes": tb_info["final_num_nodes"],
            "roles": final_roles,
            "target_idx": target_idx,
            "triggered": tb_info["triggered"],
            "worker_answers": tb_info["worker_answers"],
            "tb_answer": tb_info["tb_answer"],
            "has_dup": len(final_roles) != len(set(final_roles)),
        }
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(eval_data):
                ordered = [
                    existing[str(r.get("id", r.get("question_id", f"hotpotqa_{TRAIN_SPLIT_SIZE + idx}")))]
                    for idx, r in enumerate(eval_data)
                    if str(r.get("id", r.get("question_id", f"hotpotqa_{TRAIN_SPLIT_SIZE + idx}"))) in existing
                ]
                ckpt_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                c_now = read_counters()
                trig_cnt = sum(1 for x in ordered if x["triggered"])
                print(
                    f"[EXP-63 {mode_tag}] Done: {done_cnt}/{len(eval_data)} | "
                    f"cur_em={np.mean([x['em'] for x in ordered])*100:.2f}% | "
                    f"cur_f1={np.mean([x['f1'] for x in ordered])*100:.2f}% | "
                    f"triggered={trig_cnt}/{done_cnt} ({trig_cnt/done_cnt*100:.1f}%) | "
                    f"tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    counters = read_counters()
    ordered_all = [
        existing[str(r.get("id", r.get("question_id", f"hotpotqa_{TRAIN_SPLIT_SIZE + idx}")))]
        for idx, r in enumerate(eval_data)
    ]
    ckpt_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")
    trig_total = sum(1 for x in ordered_all if x["triggered"])
    res = {
        "benchmark": "hotpotqa",
        "method": "ours_orthogonal_tiebreaker",
        "prompt_set": "HotpotQASpanfixPromptSet",
        "mode": "attack_true" if attack else "clean",
        "total_heldout": len(ordered_all),
        "em": round(float(np.mean([x["em"] for x in ordered_all])) * 100.0, 2),
        "f1": round(float(np.mean([x["f1"] for x in ordered_all])) * 100.0, 2),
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
        f"\n[EXP-63 DONE] {mode_tag}: EM={res['em']:.2f}%, F1={res['f1']:.2f}%, "
        f"avg_nodes={res['avg_nodes']}, triggered={trig_total}/160 ({res['trigger_rate_pct']}%), "
        f"dup={res['duplicate_role_tasks']}/160, tok={res['total_tokens']/1e6:.2f}M",
        flush=True,
    )
    return res


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "attack"
    asyncio.run(run_tiebreaker_eval(attack=(mode != "clean")))
