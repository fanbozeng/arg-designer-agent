"""EXP-33: Generate code with EXP-18 on MBPP+ (338) & HumanEval+ (124) and evaluate with official EvalPlus.

Reuses cached enriched_pool.pt (0 enrichment API calls), saves full generated solutions to
samples.jsonl every 20 tasks (checkpointing), then runs official `evalplus.evaluate` to report
both Base Pass@1 and strict Plus Pass@1 aligned 100% with Work 1 (GDesigner).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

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
from experiment.run_exp24_dedup_and_cross_llm import train_exp18_model
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config
from experiment.run_unified_5benchmarks import TRAIN_SPLIT_SIZE, format_task, load_benchmark


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


async def generate_samples(benchmark: str, out_dir: Path, sm: SentenceTransformer) -> Path:
    samples_path = out_dir / f"{benchmark}_samples.jsonl"
    existing: Dict[str, Dict[str, Any]] = {}
    if samples_path.exists():
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[obj["task_id"]] = obj
        print(f"[EXP-33 {benchmark}] Resuming with {len(existing)} completed samples", flush=True)

    cfg = get_domain_config(benchmark)
    all_records, _ = load_benchmark(benchmark)
    eval_data = all_records[TRAIN_SPLIT_SIZE:]
    model = train_exp18_model(benchmark)
    sem = asyncio.Semaphore(6)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def gen_one(rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done_cnt
        tid = rec["task_id"]
        if tid in existing:
            return existing[tid]
        task_text = format_task(benchmark, rec)
        emb = torch.tensor(sm.encode(task_text), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=tid, no_repeat_roles=True)[0]
        pyg_data = convert_to_pyg_graph(g, task_text)
        tg = TestGraph(domain=cfg["domain"], llm_name="qwen-flash", decision_method=cfg["decision_method"], pyg_data=pyg_data)
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": task_text}, cfg["num_rounds"]), timeout=120)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        code = extract_python_code(str(raw_ans))
        # For humaneval, if model output doesn't include prompt/def, prepend prompt
        if benchmark == "humaneval_plus" and rec.get("entry_point") and f"def {rec['entry_point']}" not in code:
            solution = rec["prompt"] + "\n" + code
        else:
            solution = code
        row = {"task_id": tid, "solution": solution}
        async with lock:
            existing[tid] = row
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_data):
                samples_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in existing.values()) + "\n", encoding="utf-8")
                print(f"[EXP-33 {benchmark}] Generated: {done_cnt}/{len(eval_data)}", flush=True)
        return row

    rows = await asyncio.gather(*[gen_one(r) for r in eval_data])
    samples_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return samples_path


def run_evalplus_cli(dataset: str, samples_path: Path) -> Dict[str, Any]:
    evalplus_py = "/Users/caobenhui/Documents/01工作/项目学习/魔改idea/GDesigner/.venv/bin/python"
    heldout_rows = [json.loads(ln) for ln in samples_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    heldout_map = {r["task_id"]: r for r in heldout_rows}
    heldout_tids = set(heldout_map.keys())

    # Fetch full official EvalPlus task_ids so evalplus.evaluate passes its completeness assertion
    fn_name = "get_mbpp_plus" if dataset == "mbpp" else "get_human_eval_plus"
    tid_proc = subprocess.run(
        [evalplus_py, "-c", f"import json; from evalplus.data import {fn_name}; print(json.dumps(list({fn_name}().keys())))"],
        capture_output=True,
        text=True,
        check=True,
    )
    all_tids: List[str] = json.loads(tid_proc.stdout.strip().splitlines()[-1])

    padded_path = samples_path.with_name(samples_path.stem + "_padded.jsonl")
    padded_rows = [heldout_map.get(tid, {"task_id": tid, "solution": ""}) for tid in all_tids]
    padded_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in padded_rows) + "\n", encoding="utf-8")

    cmd = [evalplus_py, "-m", "evalplus.evaluate", "--dataset", dataset, "--samples", str(padded_path)]
    print(f"[EXP-33] Running official EvalPlus ({len(heldout_tids)} held-out / {len(all_tids)} total): {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout, flush=True)
    if proc.returncode != 0:
        print(proc.stderr, flush=True)
    eval_json = padded_path.with_name(padded_path.stem + "_eval_results.json")
    if not eval_json.exists():
        return {"error": "eval_results.json not found", "stdout": proc.stdout[-500:], "stderr": proc.stderr[-500:]}
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    eval_map = data.get("eval", {})
    heldout_eval = {tid: eval_map[tid] for tid in heldout_tids if tid in eval_map}
    total = len(heldout_eval)
    base_pass = sum(1 for v in heldout_eval.values() if v and v[0].get("base_status") == "pass")
    plus_pass = sum(
        1 for v in heldout_eval.values() if v and v[0].get("base_status") == "pass" and v[0].get("plus_status") == "pass"
    )
    return {
        "dataset": dataset,
        "total_heldout": total,
        "base_pass": base_pass,
        "base_acc": round(base_pass / max(total, 1) * 100.0, 2),
        "plus_pass": plus_pass,
        "plus_acc": round(plus_pass / max(total, 1) * 100.0, 2),
    }


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"

    out_dir = REPO_ROOT / "results/exp33_evalplus_strict"
    out_dir.mkdir(parents=True, exist_ok=True)
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    summary: Dict[str, Any] = {}
    for bench, ep_ds in (("mbpp_plus", "mbpp"), ("humaneval_plus", "humaneval")):
        sp = await generate_samples(bench, out_dir, sm)
        res = run_evalplus_cli(ep_ds, sp)
        summary[bench] = res
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[EXP-33 {bench}] EVALPLUS STRICT RESULT:", json.dumps(res, ensure_ascii=False), flush=True)

    print("[EXP-33] ALL STRICT EVALPLUS EVALS COMPLETE.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
