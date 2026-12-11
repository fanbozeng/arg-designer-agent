"""EXP-26: Zero-shot transfer from AQuA-trained models to AIME 2025 (30 math competition tasks).

Compares Official Native ARG-Designer vs EXP-18 (Full v2) using qwen-flash.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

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
from experiment.run_exp23b_official_robustness import load_native_model
from experiment.run_exp24_dedup_and_cross_llm import train_exp18_model
from experiment.run_pilot_dag_dpo_general import convert_to_pyg_graph, get_domain_config


def extract_aime_int(text: str) -> str:
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    cand = boxed[-1] if boxed else text
    nums = re.findall(r"-?\d+", cand.replace(",", ""))
    return nums[-1].lstrip("0") or "0" if nums else ""


async def eval_aime(tag: str, model: Any, no_repeat_roles: bool, sm: SentenceTransformer, records: List[Dict[str, Any]], out_json: Path) -> Dict[str, Any]:
    cfg = get_domain_config("aqua")
    sem = asyncio.Semaphore(6)
    done = 0
    correct = 0

    async def eval_one(rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done, correct
        q = rec["question"]
        gold = str(rec["answer"]).strip().lstrip("0") or "0"
        prompt_task = f"{q}\nPlease reason step by step and put your final integer answer in \\boxed{{}}."
        emb = torch.tensor(sm.encode(prompt_task), device="cpu").float()
        g = model.sample(num_samples=1, batch_size=1, task_embedding=emb, question_id=str(rec["id"]), no_repeat_roles=no_repeat_roles)[0]
        pyg_data = convert_to_pyg_graph(g, prompt_task)
        tg = TestGraph(domain="hotpotqa", llm_name="qwen-flash", decision_method=cfg["decision_method"], pyg_data=pyg_data)
        async with sem:
            try:
                raw_ans = await asyncio.wait_for(tg.arun({"task": prompt_task}, cfg["num_rounds"]), timeout=180)
                if isinstance(raw_ans, list):
                    raw_ans = raw_ans[0] if raw_ans else ""
            except Exception:
                raw_ans = ""
        pred = extract_aime_int(str(raw_ans))
        acc = 1.0 if pred == gold else 0.0
        done += 1
        correct += int(acc)
        if done % 10 == 0 or done == len(records):
            print(f"[EXP-26 {tag}] Progress: {done}/{len(records)} | cur_acc={correct/done*100:.2f}% ({correct}/{done})", flush=True)
        return {"id": rec["id"], "gold": gold, "pred": pred, "acc": acc, "num_nodes": g.number_of_nodes()}

    results = await asyncio.gather(*[eval_one(r) for r in records])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "tag": tag,
        "accuracy": float(np.mean([r["acc"] for r in results])) * 100.0,
        "correct": int(sum(r["acc"] for r in results)),
        "total": len(results),
        "avg_nodes": float(np.mean([r["num_nodes"] for r in results])),
    }


async def main() -> None:
    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "8192"

    records = [json.loads(line) for line in (REPO_ROOT / "datasets/math_hard/aime2025.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    out_dir = REPO_ROOT / "results/exp26_aime2025"
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    off_ckpt = REPO_ROOT / "results/exp01_recheck/aqua_orig/argdesigner_work_aqua_seed42/model/best_model.pth"
    off_m = load_native_model(off_ckpt)
    res_off = await eval_aime("official_native", off_m, False, sm, records, out_dir / "official_per_task.json")

    exp18_m = train_exp18_model("aqua")
    res_18 = await eval_aime("exp18_v2", exp18_m, True, sm, records, out_dir / "exp18_per_task.json")

    summary = {"official_native": res_off, "exp18_v2": res_18}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-26] AIME 2025 SUMMARY:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
