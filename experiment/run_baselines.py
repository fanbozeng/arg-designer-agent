import argparse
import asyncio
import json
import os
import re
import sys
import time
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mas_framework.llm.llm_registry import LLMRegistry
import mas_framework.llm.gpt_chat  # noqa: F401
from mas_framework.tools.reader.readers import JSONLReader
from mas_framework.tools.coding.python_executor import PyExecutor
from mas_framework.utils.globals import PromptTokens, CompletionTokens
from datasets.aqua_dataset import aqua_data_process, aqua_get_predict


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def build_messages(dataset_name: str, method: str, record: dict):
    if dataset_name == "aqua":
        question = record["task"]
        if method == "vanilla":
            sys_prompt = "You are a helpful math assistant. Answer the multiple-choice question directly with the final option letter in the format 'The answer is <LETTER>'."
            user_prompt = f"{question}\nGive your final answer directly in the format: The answer is <A/B/C/D/E>."
        elif method == "cot":
            sys_prompt = "You are a helpful math assistant. Solve the multiple-choice question step by step, and conclude with 'The answer is <LETTER>'."
            user_prompt = f"{question}\nLet's think step by step. At the end, state the final option letter clearly in the format: The answer is <A/B/C/D/E>."
        else:
            raise ValueError(f"Unknown method: {method}")
        return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]

    if dataset_name == "humaneval":
        prompt = record["prompt"]
        if method == "vanilla":
            sys_prompt = "You are an expert Python programmer. Complete the given Python function directly. Output only valid Python code inside a ```python``` block."
            user_prompt = f"Complete the following Python function:\n\n{prompt}"
        elif method == "cot":
            sys_prompt = "You are an expert Python programmer. Think step by step about edge cases and algorithm design, then provide the complete final Python function inside a ```python``` code block."
            user_prompt = f"Let's think step by step to solve this programming problem, then output the complete Python function inside a ```python``` code block:\n\n{prompt}"
        else:
            raise ValueError(f"Unknown method: {method}")
        return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]

    raise ValueError(f"Unknown dataset: {dataset_name}")


async def run_one(llm, dataset_name: str, method: str, record: dict, sem: asyncio.Semaphore):
    messages = build_messages(dataset_name, method, record)
    async with sem:
        try:
            resp = await llm.agen(messages)
        except Exception as e:
            return {"is_solved": False, "error": str(e), "response": ""}

    if dataset_name == "aqua":
        pred = aqua_get_predict(resp or "")
        is_solved = str(pred).strip().upper() == str(record["answer"]).strip().upper()
        return {"is_solved": is_solved, "pred": pred, "answer": record["answer"], "response": resp}
    else:
        code = extract_python_code(resp or "")
        executor = PyExecutor()
        is_solved, _, _ = executor.execute(code, [record["test"]], timeout=20)
        return {"is_solved": bool(is_solved), "code": code, "response": resp}


async def evaluate(dataset_name: str, method: str, llm_name: str, split_path: str, dataset_path: str, concurrency: int, limit: int | None):
    raw = JSONLReader.parse_file(dataset_path)
    if dataset_name == "aqua":
        full_dataset = aqua_data_process(raw)
    else:
        full_dataset = raw

    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)
    test_indices = split["test_indices"]
    test_data = [full_dataset[i] for i in test_indices]
    if limit:
        test_data = test_data[:limit]

    llm = LLMRegistry.get(llm_name)
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()

    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()
    tasks = [run_one(llm, dataset_name, method, rec, sem) for rec in test_data]

    results = []
    solved = 0
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"{dataset_name}-{method}"):
        res = await coro
        results.append(res)
        if res["is_solved"]:
            solved += 1

    elapsed = time.time() - t0
    acc = solved / len(test_data) * 100.0 if test_data else 0.0
    p_tok = int(PromptTokens.instance().value)
    c_tok = int(CompletionTokens.instance().value)

    summary = {
        "dataset": dataset_name,
        "method": method,
        "llm_name": llm_name,
        "total_tasks": len(test_data),
        "solved_tasks": solved,
        "accuracy": round(acc, 2),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": p_tok + c_tok,
        "elapsed_sec": round(elapsed, 2),
    }
    print(f"[RESULT] {json.dumps(summary, ensure_ascii=False)}")
    return summary


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["aqua", "humaneval"], required=True)
    parser.add_argument("--methods", nargs="+", default=["vanilla", "cot"])
    parser.add_argument("--llm_name", default="qwen-flash")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output_summary", default="baseline_summary.jsonl")
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if args.dataset == "aqua":
        split_path = os.path.join(repo_root, "experiment", "aqua", "task_split_aqua.json")
        dataset_path = os.path.join(repo_root, "datasets", "AQuA", "AQuA.jsonl")
    else:
        split_path = os.path.join(repo_root, "experiment", "humaneval", "task_split_humaneval.json")
        dataset_path = os.path.join(repo_root, "datasets", "humaneval", "humaneval-py.jsonl")

    summaries = []
    for method in args.methods:
        s = await evaluate(args.dataset, method, args.llm_name, split_path, dataset_path, args.concurrency, args.limit)
        summaries.append(s)
        with open(args.output_summary, "a", encoding="utf-8") as f:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
