"""EXP-66B: TopoDIM (ACL 2026) Remaining 3-Domain Completion (MBPP+, AQuA-RAT, HotpotQA).

Completes the FULL 5-domain 996-task evaluation for TopoDIM (ACL 2026) by preserving completed
EXP-65B results (HumanEval+ 124, MMLU-Pro 160) and running:
- MBPP+ (40 train + 338 Held-Out, official EvalPlus Strict Plus, aligned `assert` parser, rounds=2)
- AQuA-RAT (40 train + 214 Held-Out, exact choice accuracy, rounds=1)
- HotpotQA (40 train + 160 Held-Out, official EM & F1, aligned native `HotpotQAPromptSet`, rounds=1)
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from dotenv import load_dotenv

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["LLM_TEMPERATURE"] = "1.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = REPO_ROOT.parent.parent
TOPODIM_ROOT = WORK_ROOT / "TopoDIM-main"
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"

if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)
if (REPO_ROOT / ".env").exists():
    load_dotenv(REPO_ROOT / ".env", override=False)
os.environ["LLM_TEMPERATURE"] = "1.0"

if "ollama" not in sys.modules:
    _ollama_stub = types.ModuleType("ollama")
    _ollama_stub.Client = object
    _ollama_stub.AsyncClient = object
    sys.modules["ollama"] = _ollama_stub
if "aiolimiter" not in sys.modules:
    _al_stub = types.ModuleType("aiolimiter")

    class _DummyLimiter:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    _al_stub.AsyncLimiter = _DummyLimiter
    sys.modules["aiolimiter"] = _al_stub

if str(TOPODIM_ROOT) not in sys.path:
    sys.path.insert(0, str(TOPODIM_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from Topodim.agents.final_decision import FinalWriteCode as TD_FinalWriteCode
from Topodim.graph.graph import Graph as TopodimGraph
from Topodim.llm.format import Message as TopodimMessage
from Topodim.llm.llm import LLM as TopodimLLM
from Topodim.llm.llm_registry import LLMRegistry as TopodimLLMRegistry
from Topodim.prompt.mmlu_prompt_set import MMLUPromptSet as TD_MMLUPromptSet, ROLE_DESCRIPTION as TD_MMLU_ROLES
from Topodim.prompt.prompt_set_registry import PromptSetRegistry as TD_PromptSetRegistry
import Topodim.agents  # noqa: F401
import Topodim.prompt  # noqa: F401

from experiment.run_unified_5benchmarks import (
    TRAIN_SPLIT_SIZE,
    format_task,
    grade_record,
    load_benchmark,
)


# 1. Align MBPP+ public `assert` parsing in TopoDIM's FinalWriteCode (same fairness fix as Work 1/2 & baselines)
def _aligned_extract_example(self, prompt: Any) -> list:
    txt = prompt["task"] if isinstance(prompt, dict) else str(prompt)
    lines = (line.strip() for line in txt.split("\n") if line.strip())
    results = []
    lines_iter = iter(lines)
    for line in lines_iter:
        if line.startswith(">>>"):
            function_call = line[4:]
            expected_output = next(lines_iter, None)
            if expected_output:
                results.append(f"assert {function_call} == {expected_output}")
        elif line.startswith("assert "):
            results.append(line)
    return results


TD_FinalWriteCode.extract_example = _aligned_extract_example


# 2. Register exact aligned native HotpotQAPromptSet in TopoDIM's PromptSetRegistry
@TD_PromptSetRegistry.register("hotpotqa")
class TD_HotpotQAPromptSet(TD_MMLUPromptSet):
    @staticmethod
    def get_constraint():
        return (
            "Reason step by step using the provided reference passages. "
            "You may refer to other agents' analyses with critical thinking. "
            "End your reply with: Final Answer: <concise exact answer>"
        )

    @staticmethod
    def get_description(role):
        desc = TD_MMLU_ROLES.get(role, "")
        return desc + (
            "\nUse the reference passages and any peer agents' analyses critically. "
            "Give a concise reasoning trace and end with: Final Answer: <concise exact answer>\n"
        )

    @staticmethod
    def get_analyze_constraint(role):
        return TD_HotpotQAPromptSet.get_description(role)

    @staticmethod
    def get_decision_constraint():
        return (
            "You are the final decision maker for a multi-hop reading comprehension question. "
            "Review the reference passages and all agents' answers carefully, then output ONLY "
            "the concise final answer on the final line as: Final Answer: <concise exact answer>"
        )

    def postprocess_answer(self, answer):
        return answer[0] if isinstance(answer, list) and answer else str(answer or "")


_COUNTERS = {"prompt_tokens": 0, "completion_tokens": 0, "api_calls": 0}


def reset_td_counters() -> None:
    _COUNTERS["prompt_tokens"] = 0
    _COUNTERS["completion_tokens"] = 0
    _COUNTERS["api_calls"] = 0


def read_td_counters() -> Dict[str, int]:
    return {
        "prompt_tokens": _COUNTERS["prompt_tokens"],
        "completion_tokens": _COUNTERS["completion_tokens"],
        "total_tokens": _COUNTERS["prompt_tokens"] + _COUNTERS["completion_tokens"],
        "api_calls": _COUNTERS["api_calls"],
    }


MINE_BASE_URL = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL") or ""
MINE_API_KEY = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or ""


@retry(wait=wait_random_exponential(max=60), stop=stop_after_attempt(3))
async def _td_achat(model: str, msg_dicts: List[Dict[str, str]]) -> str:
    client = AsyncOpenAI(base_url=MINE_BASE_URL, api_key=MINE_API_KEY)
    comp = await client.chat.completions.create(
        messages=msg_dicts,
        model=model,
        max_tokens=1000,
        temperature=1.0,
        extra_body={"enable_thinking": False},
    )
    _COUNTERS["api_calls"] += 1
    if getattr(comp, "usage", None) is not None:
        _COUNTERS["prompt_tokens"] += int(comp.usage.prompt_tokens or 0)
        _COUNTERS["completion_tokens"] += int(comp.usage.completion_tokens or 0)
    return comp.choices[0].message.content or ""


class QwenFlashTopodimAdapter(TopodimLLM):
    def __init__(self, model_name: str = "qwen-flash"):
        self.model_name = model_name

    async def agen(
        self,
        messages: Union[List[TopodimMessage], str],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> str:
        if isinstance(messages, str):
            msg_dicts = [{"role": "user", "content": messages}]
        else:
            msg_dicts = [
                {"role": m.role, "content": m.content} if hasattr(m, "role") else m
                for m in messages
            ]
        return await _td_achat(self.model_name, msg_dicts)

    def gen(self, *args, **kwargs):
        raise NotImplementedError("Use async agen")


TopodimLLMRegistry.get = classmethod(
    lambda cls, model_name="qwen-flash": QwenFlashTopodimAdapter(model_name or "qwen-flash")
)


def get_temp(it: int, total: int, init_t: float = 2.0, final_t: float = 0.5) -> float:
    if total <= 0:
        return final_t
    return init_t - (init_t - final_t) * max(0.0, min(1.0, it / total))


async def run_topodim_benchmark(benchmark: str, out_dir: Path) -> Dict[str, Any]:
    bdir = out_dir / benchmark
    bdir.mkdir(parents=True, exist_ok=True)
    meta_path = bdir / "summary.json"
    if meta_path.exists():
        print(f"[EXP-66B] Skipping completed ({benchmark})", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    is_code = benchmark in ("humaneval_plus", "mbpp_plus")
    domain = "humaneval" if is_code else ("hotpotqa" if benchmark == "hotpotqa" else "mmlu")
    agent_type = "CodeWriting" if is_code else "AnalyzeAgent"
    decision_method = "FinalWriteCode" if is_code else "FinalRefer"
    num_rounds = 2 if is_code else 1
    div_weight = 0.5 if is_code else 0.8
    ent_weight = 0.01
    batch_size = 4
    num_iters = 10

    all_records, all_ids = load_benchmark(benchmark)
    train_data = all_records[:TRAIN_SPLIT_SIZE]
    eval_data = all_records[TRAIN_SPLIT_SIZE:]

    n_agents = 5
    fixed_spatial = [[1 if i != j else 0 for j in range(n_agents)] for i in range(n_agents)]
    fixed_temporal = [[1 for _ in range(n_agents)] for _ in range(n_agents)]
    graph = TopodimGraph(
        domain=domain,
        llm_name="qwen-flash",
        agent_names=[agent_type] * n_agents,
        decision_method=decision_method,
        optimized_spatial=True,
        optimized_temporal=False,
        fixed_spatial_masks=fixed_spatial,
        fixed_temporal_masks=fixed_temporal,
    )

    ckpt_model_path = bdir / "topodim_rgcn.pth"
    train_counters = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "api_calls": 0}
    if ckpt_model_path.exists():
        print(f"[EXP-66B {benchmark}] Loading trained TopoDIM R-GCN from {ckpt_model_path}", flush=True)
        graph.rgcn.load_state_dict(torch.load(ckpt_model_path, map_location="cpu", weights_only=True))
    else:
        print(
            f"[EXP-66B {benchmark}] Training TopoDIM R-GCN ({num_iters} iters x {batch_size} = {TRAIN_SPLIT_SIZE} train tasks, rounds={num_rounds})...",
            flush=True,
        )
        reset_td_counters()
        graph.rgcn.train()
        optimizer = torch.optim.Adam(graph.rgcn.parameters(), lr=0.01)
        baseline_reward = None

        for it in range(num_iters):
            batch = train_data[it * batch_size : (it + 1) * batch_size]
            temp = get_temp(it, num_iters, 2.0, 0.5)
            coros = []
            for rec in batch:
                rg = copy.deepcopy(graph)
                rg.rgcn = graph.rgcn
                rg.temperature = temp
                task_text = format_task(benchmark, rec)
                coros.append(asyncio.wait_for(rg.arun({"task": task_text}, num_rounds), timeout=120))
            raw_results = await asyncio.gather(*coros, return_exceptions=True)

            loss_list = []
            rewards = []
            valid_pairs = []
            for rec, res in zip(batch, raw_results):
                if isinstance(res, Exception):
                    continue
                raw_ans, log_prob, div_score, ent_score = res
                ans_str = str(raw_ans[0]) if isinstance(raw_ans, list) and raw_ans else str(raw_ans or "")
                acc, rew, _ = grade_record(benchmark, rec, ans_str, "train")
                util = float(rew) if benchmark == "hotpotqa" else float(acc)
                div_val = float(div_score.detach().item()) if hasattr(div_score, "detach") else float(div_score)
                tr = util + div_weight * div_val
                rewards.append(tr)
                valid_pairs.append((tr, log_prob, ent_score))

            if valid_pairs:
                b_mean = sum(rewards) / len(rewards)
                baseline_reward = b_mean if baseline_reward is None else (0.9 * baseline_reward + 0.1 * b_mean)
                for tr, lp, es in valid_pairs:
                    adv = tr - baseline_reward
                    loss_list.append(-lp * adv - ent_weight * es)
                total_loss = torch.mean(
                    torch.stack([x if isinstance(x, torch.Tensor) else torch.tensor(float(x)) for x in loss_list])
                )
                if total_loss.requires_grad:
                    optimizer.zero_grad()
                    total_loss.backward()
                    optimizer.step()
                print(
                    f"[EXP-66B {benchmark} train] iter {it+1}/{num_iters} | T={temp:.2f} | "
                    f"mean_rew={b_mean:.3f} | loss={float(total_loss.item()):.3f} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

        train_counters = read_td_counters()
        torch.save(graph.rgcn.state_dict(), ckpt_model_path)

    # Phase 2: Frozen Held-Out Evaluation
    graph.rgcn.eval()
    graph.optimized_spatial = False
    graph.optimized_temporal = False

    ckpt_path = bdir / "per_task.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for obj in json.loads(ckpt_path.read_text(encoding="utf-8")):
            existing[obj["task_id"]] = obj
        print(f"[EXP-66B {benchmark} eval] Resuming {len(existing)}/{len(eval_data)}", flush=True)

    reset_td_counters()
    t_eval = time.time()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    done_cnt = len(existing)

    async def eval_one(i: int, rec: Dict[str, Any]) -> None:
        nonlocal done_cnt
        tid = str(rec.get("task_id", rec.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + i}")))
        if tid in existing:
            return
        task_text = format_task(benchmark, rec)
        async with sem:
            rg = copy.deepcopy(graph)
            rg.rgcn = graph.rgcn
            rg.temperature = 0.5
            try:
                with torch.no_grad():
                    res = await asyncio.wait_for(rg.arun({"task": task_text}, num_rounds), timeout=120)
                raw_ans = res[0]
                ans_str = str(raw_ans[0]) if isinstance(raw_ans, list) and raw_ans else str(raw_ans or "")
            except Exception:
                ans_str = ""
        acc, rew, meta = grade_record(benchmark, rec, ans_str, "eval")
        row = {
            "task_id": tid,
            "acc": float(acc),
            "reward": float(rew),
            "num_nodes": n_agents,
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
                c_now = read_td_counters()
                print(
                    f"[EXP-66B {benchmark} eval] Done: {done_cnt}/{len(eval_data)} | "
                    f"cur_acc={np.mean([x['acc'] for x in ordered]) * 100:.2f}% | "
                    f"cur_rew={np.mean([x['reward'] for x in ordered]) * 100:.2f}% | "
                    f"eval_tokens={c_now['total_tokens']:,} | elapsed={time.time() - t_eval:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[eval_one(i, r) for i, r in enumerate(eval_data)])
    eval_counters = read_td_counters()
    ordered_all = [
        existing[str(r.get("task_id", r.get("id", f"{benchmark}_{TRAIN_SPLIT_SIZE + idx}")))]
        for idx, r in enumerate(eval_data)
    ]
    ckpt_path.write_text(json.dumps(ordered_all, indent=2, ensure_ascii=False), encoding="utf-8")

    res: Dict[str, Any] = {
        "benchmark": benchmark,
        "method": "TopoDIM (ACL'26)",
        "num_rounds": num_rounds,
        "total_heldout": len(ordered_all),
        "raw_acc": round(float(np.mean([x["acc"] for x in ordered_all])) * 100.0, 2),
        "reward_f1": round(float(np.mean([x["reward"] for x in ordered_all])) * 100.0, 2),
        "avg_nodes": float(n_agents),
        "train_tokens": train_counters["total_tokens"],
        "train_api_calls": train_counters["api_calls"],
        **eval_counters,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    if benchmark == "mbpp_plus":
        sol_map = {x["task_id"]: x["solution"] for x in ordered_all}
        samples_path = bdir / "mbpp_plus_samples.jsonl"
        with samples_path.open("w", encoding="utf-8") as sf:
            for tid in all_ids:
                sf.write(json.dumps({"task_id": tid, "solution": sol_map.get(tid, "pass")}, ensure_ascii=False) + "\n")
        cmd = [sys.executable, "-m", "evalplus.evaluate", "--dataset", "mbpp", "--samples", str(samples_path)]
        subprocess.run(cmd, check=True)
        eval_res_path = bdir / "mbpp_plus_samples_eval_results.json"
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
    print(f"[EXP-66B DONE] {benchmark}: {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


async def main() -> None:
    out_dir = REPO_ROOT / "results/exp65_2026_baselines_pilot/topodim"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for b in ("humaneval_plus", "mmlu_pro", "mbpp_plus", "aqua", "hotpotqa"):
        summary[b] = await run_topodim_benchmark(b, out_dir)
    (out_dir / "summary_5domains.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXP-66B TopoDIM (ACL'26) FULL 5-DOMAIN SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
