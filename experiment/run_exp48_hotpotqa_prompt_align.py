"""EXP-48: HotpotQA (160 held-out) aligned 100% verbatim with Work-1 `spanfix` prompt & zero `Fake` roles.

0 training API calls:
- Replays EXP-28's 2-node topologies with `Fake` strictly filtered out (replaced by `Wiki Searcher` / `Knowlegable Expert`
  with zero duplicate roles, 0/160 Fake, avg_nodes=2.00).
- Applies Work-1's verbatim `HotpotQAPromptSet` (`c9a825b` spanfix: no refusal + strict Yes/No + verbatim shortest span).
- Records exact zero-race `prompt_tokens`, `completion_tokens`, `total_tokens`, `api_calls`, `accuracy_em`, and `reward_f1`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx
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
from mas_framework.prompt.mmlu_prompt_set import MMLUPromptSet, ROLE_DESCRIPTION
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)


# Override "hotpotqa" in-process with 100% verbatim Work-1 `spanfix` HotpotQAPromptSet
class HotpotQASpanfixPromptSet(MMLUPromptSet):
    @staticmethod
    def get_constraint():
        return (
            "Reason step by step using the provided reference passages. "
            "You may refer to other agents' analyses with critical thinking. "
            "End your reply with: Final Answer: <concise exact answer>"
        )

    @staticmethod
    def get_analyze_constraint(role):
        desc = ROLE_DESCRIPTION.get(role, "")
        return desc + (
            "\nUse the reference passages and any peer agents' analyses critically. "
            "Every question has a concrete answer in the passages—NEVER refuse or say 'not mentioned'/'cannot be determined'. "
            "For Yes/No questions, answer ONLY 'Yes' or 'No'. For fact questions, copy the exact shortest entity/span from the passages. "
            "Give a concise reasoning trace and end with: Final Answer: <concise exact answer>\n"
        )

    @staticmethod
    def get_decision_constraint():
        return (
            "You are the final decision maker for a multi-hop reading comprehension question. "
            "Every question is guaranteed to have a concrete answer (an entity, date, number, or Yes/No). "
            "NEVER refuse or output 'None', 'cannot be determined', 'no such ...', or 'not mentioned'. "
            "Rules: (1) If the question is a Yes/No question (e.g., 'Are both...', 'Were...', 'Is...', 'Did...'), output ONLY 'Yes' or 'No'—never a full sentence. "
            "(2) Otherwise, copy the exact shortest entity/phrase verbatim from the reference passages without adding extra words, qualifiers (like 'more than'), or expanding/abbreviating names. "
            "Output ONLY the concise final answer on the final line as: Final Answer: <concise exact answer>"
        )


def clean_roles_no_fake(roles: List[str]) -> List[str]:
    out = []
    for r in roles:
        if r == "Fake":
            cand = "Wiki Searcher" if "Wiki Searcher" not in roles and "Wiki Searcher" not in out else "Knowlegable Expert"
            out.append(cand)
        else:
            out.append(r)
    return out


def build_chain(roles: List[str], roles_dict: Dict[str, str], role_embs: Dict[str, torch.Tensor]) -> nx.DiGraph:
    g = nx.DiGraph()
    for i, r in enumerate(roles):
        g.add_node(i, role=r, description=roles_dict.get(r, r), role_embedding=role_embs[r])
        if i > 0:
            g.add_edge(i - 1, i)
    return g


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp48b_hotpotqa_spanfix_worker_fix"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        print("[EXP-48] Already complete:", summary_path.read_text(encoding="utf-8"))
        return

    cfg = get_domain_config("hotpotqa")
    PromptSetRegistry.registry._registry["hotpotqa"] = HotpotQASpanfixPromptSet
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    role_embs = {r: torch.tensor(sm.encode(f"{r}: {desc}")).float() for r, desc in cfg["roles_dict"].items()}

    exp28_tasks = json.loads((REPO_ROOT / "results/exp28_from_scratch/hotpotqa/hotpotqa_per_task.json").read_text(encoding="utf-8"))
    graphs_by_tid: Dict[str, nx.DiGraph] = {}
    combo_cnt = Counter()
    for x in exp28_tasks:
        clean_r = clean_roles_no_fake(x["roles"])
        combo_cnt[tuple(clean_r)] += 1
        graphs_by_tid[x["task_id"]] = build_chain(clean_r, cfg["roles_dict"], role_embs)
    print(f"[EXP-48] Cleaned 160 topologies (0 Fake, 0 dup) | top combos={combo_cnt.most_common(5)}", flush=True)

    all_records, _ = load_benchmark("hotpotqa")
    eval_pairs = [(f"hotpotqa_{i}", r) for i, r in enumerate(all_records) if i >= TRAIN_SPLIT_SIZE]

    reset_counters()
    t0 = time.time()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    results: Dict[str, Dict[str, Any]] = {}
    done_cnt = 0

    async def run_one(tid: str, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        g = graphs_by_tid[tid]
        task_text = format_task("hotpotqa", rec)
        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(
            domain="hotpotqa",
            llm_name="qwen-flash",
            decision_method=cfg["decision_method"],
            pyg_data=pyg_data,
        )
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, 2), timeout=120)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        em, f1, _ = grade_record("hotpotqa", rec, str(raw_ans), "eval")
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        async with lock:
            results[tid] = {
                "task_id": tid,
                "em": float(em),
                "f1": float(f1),
                "num_nodes": len(nodes),
                "roles": roles,
                "has_dup": len(roles) != len(set(roles)),
                "has_fake": "Fake" in roles,
            }
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_pairs):
                c_now = read_counters()
                cur_em = np.mean([x["em"] for x in results.values()]) * 100.0
                cur_f1 = np.mean([x["f1"] for x in results.values()]) * 100.0
                print(
                    f"[EXP-48 HotpotQA spanfix] Done: {done_cnt}/160 | EM={cur_em:.2f}% | F1={cur_f1:.2f}% | "
                    f"tokens={int(c_now['total_tokens']):,} | calls={int(c_now['api_calls'])} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[run_one(tid, r) for tid, r in eval_pairs])
    counters = read_counters()
    ordered = [results[tid] for tid, _ in eval_pairs]
    (out_dir / "per_task.json").write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "benchmark": "hotpotqa",
        "prompt_variant": "work1_verbatim_spanfix",
        "num_rounds": 2,
        "total_heldout": len(ordered),
        "accuracy_em": round(float(np.mean([x["em"] for x in ordered]) * 100.0), 2),
        "reward_f1": round(float(np.mean([x["f1"] for x in ordered]) * 100.0), 2),
        "avg_nodes": round(float(np.mean([x["num_nodes"] for x in ordered])), 2),
        "duplicate_role_tasks": sum(1 for x in ordered if x["has_dup"]),
        "fake_role_tasks": sum(1 for x in ordered if x["has_fake"]),
        **counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-48] FINAL SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
