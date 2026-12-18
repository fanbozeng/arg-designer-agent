"""EXP-61B: Complete 4-Domain `w/o Dedup` (no_repeat_roles=False) Ablation (836 Held-Out Tasks).

0 training API calls:
- Reuses exact frozen main-table checkpoints for:
  1. `humaneval_plus` (124): `results/exp36_code_plus_aligned/humaneval_plus/exp36_model.pth`
  2. `mbpp_plus` (338): `results/exp36_code_plus_aligned/mbpp_plus/exp36_model.pth`
  3. `aqua` (214): `results/exp38_aqua_clean_roles/exp38_model.pth`
  4. `hotpotqa` (160): `results/exp54_hotpotqa_clean5_em_align/exp54_model.pth` (with verbatim Work-1 spanfix prompt)
- Only change vs. Full: `no_repeat_roles=False` at inference time.
- Combined with existing `MMLU-Pro w/o Dedup` (72.50%, -4.38%, EXP-24), completes a 5x4 = 20/20 full ablation table.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Tuple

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

from mas_framework.graph.graph import TestGraph
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from experiment.run_exp18_domain_pilot import build_domain_args, make_model
from experiment.run_exp33_evalplus_strict import run_evalplus_cli
from experiment.run_exp46_true_robustness import extract_code, load_model_for
from experiment.run_exp48_hotpotqa_prompt_align import HotpotQASpanfixPromptSet
from experiment.run_exp54_hotpotqa_clean5_em_align import CLEAN_HOTPOT_ROLES, run_one_hotpot
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
    read_counters,
    reset_counters,
)


def load_frozen_hotpotqa_model() -> Any:
    cfg = get_domain_config("hotpotqa")
    clean_roles = {r: cfg["roles_dict"][r] for r in CLEAN_HOTPOT_ROLES}
    d = REPO_ROOT / "results/exp54_hotpotqa_clean5_em_align"
    args_obj, data_stats = build_domain_args("hotpotqa", d, clean_roles)
    model = make_model(args_obj, data_stats)
    model.load_state_dict(torch.load(d / "exp54_model.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model


async def run_domain_wo_dedup(benchmark: str, sm: SentenceTransformer, out_dir: Path) -> Dict[str, Any]:
    gdir = out_dir / benchmark
    gdir.mkdir(parents=True, exist_ok=True)
    meta_path = gdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-61B] Skipping completed ({benchmark})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    is_code = benchmark in ("humaneval_plus", "mbpp_plus")
    is_hotpot = benchmark == "hotpotqa"
    cfg = get_domain_config(benchmark)
    all_records, _ = load_benchmark(benchmark)
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    if is_hotpot:
        PromptSetRegistry.register("hotpotqa")(HotpotQASpanfixPromptSet)
        model = load_frozen_hotpotqa_model()
    else:
        model, _ = load_model_for(benchmark, "ours")

    sampled: Dict[str, Tuple[Any, str, int, list, bool]] = {}
    size_cnt = Counter()
    dup_cnt = 0
    for i, rec in enumerate(eval_data):
        tid = str(rec.get("task_id", rec.get("id", rec.get("question_id", f"{benchmark}_{TRAIN_SPLIT_SIZE + i}"))))
        task_text = format_task(benchmark, rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        # KEY ABLATION: no_repeat_roles=False
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=False)[0]
        nodes = sorted(g.nodes())
        roles = [g.nodes[n].get("role", "") for n in nodes]
        has_dup = len(roles) != len(set(roles))
        if has_dup:
            dup_cnt += 1
        size_cnt[len(nodes)] += 1
        sampled[tid] = (g, task_text, len(nodes), roles, has_dup)

    print(
        f"[EXP-61B {benchmark}] Sampled {len(eval_data)} tasks (no_repeat_roles=False): "
        f"dup={dup_cnt}/{len(eval_data)} ({dup_cnt/len(eval_data)*100:.1f}%) | sizes={dict(sorted(size_cnt.items()))}",
        flush=True,
    )

    ckpt_path = gdir / ("samples.jsonl" if is_code else "per_task.json")
    existing: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        if is_code:
            for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    obj = json.loads(ln)
                    existing[obj["task_id"]] = obj
        else:
            for obj in json.loads(ckpt_path.read_text(encoding="utf-8")):
                existing[obj["task_id"]] = obj
        print(f"[EXP-61B {benchmark}] Resuming {len(existing)}/{len(eval_data)}", flush=True)

    reset_counters()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = str(rec.get("task_id", rec.get("id", rec.get("question_id", f"{benchmark}_{TRAIN_SPLIT_SIZE + i}"))))
        if tid in existing:
            return
        g, task_text, n_nodes, roles, has_dup = sampled[tid]
        if is_hotpot:
            res = await run_one_hotpot(rec, g, sem)
            row = {
                "task_id": tid,
                "em": res["em"],
                "f1": res["f1"],
                "num_nodes": n_nodes,
                "roles": roles,
                "has_dup": has_dup,
            }
        else:
            pyg_data = convert_to_pyg_graph(g, task_text)
            tg = TestGraph(
                domain=cfg["domain"],
                llm_name="qwen-flash",
                decision_method=cfg["decision_method"],
                pyg_data=pyg_data,
            )
            async with sem:
                try:
                    raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
                    if isinstance(raw_ans, list):
                        raw_ans = raw_ans[0] if raw_ans else ""
                except Exception:
                    raw_ans = ""
            if is_code:
                row = {"task_id": tid, "solution": extract_code(str(raw_ans), rec, benchmark)}
            else:
                acc, _, meta = grade_record(benchmark, rec, str(raw_ans), "eval")
                row = {
                    "task_id": tid,
                    "acc": float(acc),
                    "gold": meta.get("Gold", ""),
                    "pred": meta.get("Pred", ""),
                    "num_nodes": n_nodes,
                    "roles": roles,
                    "has_dup": has_dup,
                }
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(eval_data):
                ordered = [
                    existing[str(r.get("task_id", r.get("id", r.get("question_id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}"))))]
                    for idx, r in enumerate(eval_data)
                    if str(r.get("task_id", r.get("id", r.get("question_id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}")))) in existing
                ]
                if is_code:
                    ckpt_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered) + "\n", encoding="utf-8")
                    extra = ""
                elif is_hotpot:
                    ckpt_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                    extra = f" | cur_em={np.mean([x['em'] for x in ordered])*100:.2f}% | cur_f1={np.mean([x['f1'] for x in ordered])*100:.2f}%"
                else:
                    ckpt_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
                    extra = f" | cur_acc={np.mean([x['acc'] for x in ordered])*100:.2f}%"
                c_now = read_counters()
                print(
                    f"[EXP-61B {benchmark}] Done: {done_cnt}/{len(eval_data)}{extra} | "
                    f"tokens={int(c_now['total_tokens']):,} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    counters = read_counters()
    ordered_all = [
        existing[str(r.get("task_id", r.get("id", r.get("question_id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}"))))]
        for idx, r in enumerate(eval_data)
    ]
    avg_nodes = round(float(np.mean([sampled[x["task_id"]][2] for x in ordered_all])), 2)
    dup_tasks = sum(1 for x in ordered_all if sampled[x["task_id"]][4])

    if is_code:
        ckpt_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered_all) + "\n", encoding="utf-8")
        ep_ds = "humaneval" if benchmark == "humaneval_plus" else "mbpp"
        ep_res = run_evalplus_cli(ep_ds, ckpt_path)
        res = {
            "benchmark": benchmark,
            "variant": "wo_dedup",
            **ep_res,
            "avg_nodes": avg_nodes,
            "duplicate_role_tasks": dup_tasks,
            "total_heldout": len(ordered_all),
            **counters,
            "elapsed_sec": round(time.time() - t0, 1),
        }
    elif is_hotpot:
        ckpt_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")
        res = {
            "benchmark": benchmark,
            "variant": "wo_dedup",
            "em": round(float(np.mean([x["em"] for x in ordered_all])) * 100.0, 2),
            "f1": round(float(np.mean([x["f1"] for x in ordered_all])) * 100.0, 2),
            "avg_nodes": avg_nodes,
            "duplicate_role_tasks": dup_tasks,
            "total_heldout": len(ordered_all),
            **counters,
            "elapsed_sec": round(time.time() - t0, 1),
        }
    else:
        ckpt_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")
        hits = sum(1 for x in ordered_all if x["acc"] >= 0.5)
        res = {
            "benchmark": benchmark,
            "variant": "wo_dedup",
            "hits": hits,
            "acc": round(hits / len(ordered_all) * 100.0, 2),
            "avg_nodes": avg_nodes,
            "duplicate_role_tasks": dup_tasks,
            "total_heldout": len(ordered_all),
            **counters,
            "elapsed_sec": round(time.time() - t0, 1),
        }

    meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[EXP-61B DONE] {benchmark}: {res}", flush=True)
    return res


async def main() -> None:
    out_dir = REPO_ROOT / "results/exp61b_wo_dedup_4domains"
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    summary: Dict[str, Any] = {}
    for bench in ("humaneval_plus", "aqua", "hotpotqa", "mbpp_plus"):
        summary[bench] = await run_domain_wo_dedup(bench, sm, out_dir)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXP-61B SUMMARY (w/o Dedup across 4 domains) ===", flush=True)
    for b, r in summary.items():
        score_str = f"Plus={r['plus_acc']:.2f}%" if "plus_acc" in r else (f"EM={r['em']:.2f}% / F1={r['f1']:.2f}%" if "em" in r else f"Acc={r['acc']:.2f}%")
        print(f"  {b:14s}: {score_str} | dup={r['duplicate_role_tasks']}/{r['total_heldout']} | nodes={r['avg_nodes']} | tok={r['total_tokens']/1e6:.2f}M", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
