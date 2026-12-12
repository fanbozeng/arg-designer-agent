"""EXP-34: Strict textbook SC@5 (CoT×5 + pure AST majority vote) on MBPP+ (338 held-out) with official EvalPlus.

100% aligned with GDesigner/experiments/run_strict_vanilla_cot.py:
- ZERO system prompt, ZERO role persona, ZERO test leakage.
- Prompt: `{rec['prompt']}\\n\\nLet's think step by step.`
- Model: qwen-flash, T=1.0, max_tokens=1000, enable_thinking=False, K=5 independent calls/task.
- Aggregation: AST syntax + entry_point filter + canonical AST string majority vote (NO 6th LLM).
- Evaluation: Official `evalplus.evaluate` reporting both Base Pass@1 and Strict Plus Pass@1 on 338 held-out tasks.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from evalplus.data import get_mbpp_plus
from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)

sys.stdout.reconfigure(encoding="utf-8")

TRAIN_SPLIT_SIZE = 40
SC_SAMPLES = 5
LLM_NAME = "qwen-flash"
TEMPERATURE = 1.0
MAX_TOKENS = 1000


def prepend_prompt_imports(prompt: str, solution: str) -> str:
    import_lines = [
        line for line in prompt.splitlines()
        if line.startswith(("import ", "from ")) and line.strip() not in solution
    ]
    if not import_lines:
        return solution
    return "\n".join(import_lines) + "\n\n" + solution


def extract_code_for_evalplus(raw: str, prompt: str, entry_point: str) -> Tuple[str, str]:
    if not raw:
        return "", ""
    blocks = re.findall(r"```(?:python)?[ \t]*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    def_pattern = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\b", flags=re.MULTILINE)
    if blocks:
        matching_blocks = [blk for blk in blocks if def_pattern.search(blk)]
        code = (matching_blocks[-1] if matching_blocks else blocks[0]).rstrip()
    else:
        unclosed = re.search(r"```(?:python)?[ \t]*\n(.*)", raw, flags=re.DOTALL | re.IGNORECASE)
        code = unclosed.group(1).rstrip() if unclosed else raw.rstrip()

    def_match = def_pattern.search(code)
    if def_match:
        prefix = code[: def_match.start()]
        kept_imports = [ln for ln in prefix.splitlines() if ln.strip().startswith(("import ", "from "))]
        clean_code = ("\n".join(kept_imports) + "\n\n" if kept_imports else "") + code[def_match.start() :].lstrip("\n")
        return clean_code, prepend_prompt_imports(prompt, clean_code)

    body_lines = code.lstrip("\n").splitlines()
    first_non_empty = next((ln for ln in body_lines if ln.strip()), "")
    if first_non_empty and not first_non_empty.startswith((" ", "\t")):
        body_lines = [f"    {ln}" if ln.strip() else ln for ln in body_lines]
    body_text = "\n".join(body_lines)
    full_solution = prompt.rstrip() + "\n" + body_text
    return body_text, full_solution


def _canonical_code_key(eval_code: str, entry_point: str) -> Tuple[bool, str]:
    if not eval_code.strip():
        return False, ""
    try:
        tree = ast.parse(eval_code)
        has_entry = any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point
            for node in ast.walk(tree)
        )
        return has_entry, ast.unparse(tree)
    except (SyntaxError, ValueError):
        return False, re.sub(r"\s+", " ", eval_code.strip())


def aggregate_sc_code(rec: Dict[str, Any], responses: List[str]) -> Dict[str, Any]:
    candidates = []
    for raw in responses:
        code, eval_code = extract_code_for_evalplus(raw, rec["prompt"], rec["entry_point"])
        valid, key = _canonical_code_key(eval_code, rec["entry_point"])
        candidates.append((valid, key, code, eval_code, raw))

    valid_cands = [c for c in candidates if c[0]]
    pool = valid_cands if valid_cands else candidates
    counts = Counter(c[1] for c in pool)
    best_key = max(counts.keys(), key=lambda k: counts[k])
    chosen = next(c for c in pool if c[1] == best_key)
    return {
        "task_id": rec["task_id"],
        "solution": chosen[3],
        "vote_count": counts[best_key],
        "valid_samples": len(valid_cands),
    }


async def call_llm(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    prompt_text: str,
) -> Tuple[str, int, int]:
    messages = [{"role": "user", "content": prompt_text}]
    for attempt in range(4):
        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=LLM_NAME,
                    messages=messages,
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                    extra_body={"enable_thinking": False},
                    timeout=90.0,
                )
            text = resp.choices[0].message.content or ""
            p_tok = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(resp.usage, "completion_tokens", 0) or 0)
            return text, p_tok, c_tok
        except Exception as e:
            if attempt == 3:
                print(f"[EXP-34] WARN call failed after retries: {e}", flush=True)
                return "", 0, 0
            await asyncio.sleep(2.0 * (attempt + 1))
    return "", 0, 0


async def main() -> None:
    t0 = time.time()
    out_dir = REPO_ROOT / "results/exp34_mbpp_sc5"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "mbpp_plus_sc5_samples.jsonl"
    stats_path = out_dir / "token_stats.json"

    problems = get_mbpp_plus()
    all_tids = list(problems.keys())
    eval_recs = [
        {"task_id": tid, "prompt": problems[tid]["prompt"], "entry_point": problems[tid]["entry_point"]}
        for tid in all_tids[TRAIN_SPLIT_SIZE:]
    ]

    existing: Dict[str, Dict[str, Any]] = {}
    if samples_path.exists():
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing[obj["task_id"]] = obj
        print(f"[EXP-34] Resuming with {len(existing)}/{len(eval_recs)} completed tasks", flush=True)

    token_stats = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "api_calls": 0}
    if stats_path.exists():
        token_stats = json.loads(stats_path.read_text(encoding="utf-8"))

    client = AsyncOpenAI(
        api_key=os.environ.get("API_KEY", ""),
        base_url=os.environ.get("BASE_URL", ""),
    )
    sem = asyncio.Semaphore(12)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def solve_one(rec: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal done_cnt
        tid = rec["task_id"]
        if tid in existing:
            return existing[tid]
        prompt_text = f"{rec['prompt']}\n\nLet's think step by step."
        results = await asyncio.gather(*[call_llm(client, sem, prompt_text) for _ in range(SC_SAMPLES)])
        texts = [r[0] for r in results]
        p_sum = sum(r[1] for r in results)
        c_sum = sum(r[2] for r in results)
        agg = aggregate_sc_code(rec, texts)
        async with lock:
            existing[tid] = agg
            token_stats["prompt_tokens"] += p_sum
            token_stats["completion_tokens"] += c_sum
            token_stats["total_tokens"] += p_sum + c_sum
            token_stats["api_calls"] += SC_SAMPLES
            done_cnt += 1
            if done_cnt % 20 == 0 or done_cnt == len(eval_recs):
                ordered = [existing[r["task_id"]] for r in eval_recs if r["task_id"] in existing]
                samples_path.write_text(
                    "\n".join(json.dumps({"task_id": x["task_id"], "solution": x["solution"]}, ensure_ascii=False) for x in ordered) + "\n",
                    encoding="utf-8",
                )
                stats_path.write_text(json.dumps(token_stats, indent=2), encoding="utf-8")
                print(
                    f"[EXP-34 SC@5 MBPP+] Done: {done_cnt}/{len(eval_recs)} | "
                    f"tokens={token_stats['total_tokens']:,} | calls={token_stats['api_calls']} | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
        return agg

    await asyncio.gather(*[solve_one(r) for r in eval_recs])
    await client.close()

    # Pad 40 train task_ids for official evalplus.evaluate CLI completeness assertion
    heldout_tids = {r["task_id"] for r in eval_recs}
    padded_path = out_dir / "mbpp_plus_sc5_samples_padded.jsonl"
    padded_rows = [
        {"task_id": tid, "solution": existing[tid]["solution"]} if tid in existing else {"task_id": tid, "solution": ""}
        for tid in all_tids
    ]
    padded_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in padded_rows) + "\n", encoding="utf-8")

    cmd = [sys.executable, "-m", "evalplus.evaluate", "--dataset", "mbpp", "--samples", str(padded_path)]
    print(f"[EXP-34] Running official EvalPlus: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout, flush=True)
    if proc.returncode != 0:
        print(proc.stderr, flush=True)

    eval_json = padded_path.with_name(padded_path.stem + "_eval_results.json")
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    eval_map = data.get("eval", {})
    heldout_eval = {tid: eval_map[tid] for tid in heldout_tids if tid in eval_map}
    total = len(heldout_eval)
    base_pass = sum(1 for v in heldout_eval.values() if v and v[0].get("base_status") == "pass")
    plus_pass = sum(
        1 for v in heldout_eval.values() if v and v[0].get("base_status") == "pass" and v[0].get("plus_status") == "pass"
    )
    summary = {
        "method": "SC@5 (CoT×5 pure AST majority vote)",
        "dataset": "mbpp_plus",
        "total_heldout": total,
        "base_pass": base_pass,
        "base_acc": round(base_pass / max(total, 1) * 100.0, 2),
        "plus_pass": plus_pass,
        "plus_acc": round(plus_pass / max(total, 1) * 100.0, 2),
        **token_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[EXP-34] FINAL SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
