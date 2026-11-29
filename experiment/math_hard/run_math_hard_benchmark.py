import argparse
import asyncio
import copy
import json
import math
import os
import random
import sys
import time
from tqdm import tqdm

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch
import numpy as np
from sentence_transformers import SentenceTransformer

from mas_framework.graph.graph import Graph, TestGraph
from mas_framework.llm.llm_registry import LLMRegistry
import mas_framework.llm.gpt_chat  # noqa: F401
import mas_framework.prompt.hard_benchmarks_prompt_set  # noqa: F401
from mas_framework.tools.reader.readers import JSONLReader
from mas_framework.utils.globals import PromptTokens, CompletionTokens

from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.train_ARGDesigner import train
from experiment.utils import get_kwargs, save_graph_with_features, load_model, generate_graph, convert_to_pyg_graph
from experiment import process_dataset as gdata
from experiment.gsm8k.gsm8k_prompt_set import ROLE_DESCRIPTION
from experiment.gsm8k.finetune_gsm8k import apply_efficiency_strategy, get_unique_simple_configs
from datasets.math_hard_dataset import math_hard_data_process, math_hard_is_correct


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COLD_START_DIR = os.path.join(REPO_ROOT, "experiment", "ColdStartData_math_hard")
FINETUNE_DATA_DIR = os.path.join(REPO_ROOT, "experiment", "FinetuneData_math_hard")
MODEL_DIR = os.path.join(REPO_ROOT, "experiment", "math_hard", "output", "math_hard_model")
SPLIT_FILE = os.path.join(REPO_ROOT, "experiment", "math_hard", "task_split_math500_l5.json")
SUMMARY_FILE = os.path.join(REPO_ROOT, "experiment", "math_hard", "math_hard_summary.jsonl")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


async def run_single_baseline(dataset_name, records, method, llm_name, concurrency=8):
    llm = LLMRegistry.get(llm_name)
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()
    sem = asyncio.Semaphore(concurrency)

    async def solve(rec):
        q = rec["task"]
        if method == "vanilla":
            msgs = [
                {"role": "system", "content": "You are a math assistant. Give the final answer directly inside \\boxed{}."},
                {"role": "user", "content": f"Solve the problem and put ONLY your final answer inside \\boxed{{}}:\n\n{q}"},
            ]
        else:
            msgs = [
                {"role": "system", "content": "You are an expert mathematician. Solve the problem step by step and put your final answer inside \\boxed{}."},
                {"role": "user", "content": f"Let's think step by step and put the final answer inside \\boxed{{}}:\n\n{q}"},
            ]
        async with sem:
            try:
                resp = await llm.agen(msgs)
            except Exception:
                resp = ""
        return math_hard_is_correct(resp or "", rec["answer"])

    t0 = time.time()
    solved = 0
    for coro in tqdm(asyncio.as_completed([solve(r) for r in records]), total=len(records), desc=f"{dataset_name}-{method}"):
        if await coro:
            solved += 1
    p_tok = int(PromptTokens.instance().value)
    c_tok = int(CompletionTokens.instance().value)
    res = {
        "dataset": dataset_name,
        "method": method,
        "llm_name": llm_name,
        "total_tasks": len(records),
        "solved_tasks": solved,
        "accuracy": round(solved / len(records) * 100.0, 2),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": p_tok + c_tok,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print("[RESULT]", json.dumps(res, ensure_ascii=False))
    with open(SUMMARY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


async def run_graph_collection(records, configs, out_dir, llm_name, batch_size=4, prefix="math500"):
    os.makedirs(out_dir, exist_ok=True)
    available_roles = list(ROLE_DESCRIPTION.keys())
    total_saved = 0
    for mode, agent_num in configs:
        kwargs = get_kwargs(mode, agent_num)
        kwargs["node_kwargs"] = [{"role": r} for r in random.choices(available_roles, k=agent_num)]
        graph = Graph(
            domain="math_hard",
            llm_name=llm_name,
            agent_names=["MathSolver"] * agent_num,
            decision_method="FinalRefer",
            **kwargs,
        )
        num_batches = math.ceil(len(records) / batch_size)
        solved = 0
        for b in tqdm(range(num_batches), desc=f"{prefix}-{mode}-{agent_num}"):
            batch = records[b * batch_size : (b + 1) * batch_size]
            tasks = []
            for idx, rec in enumerate(batch):
                g_copy = copy.deepcopy(graph)
                inp = {"task": rec["task"]}
                fg = g_copy.to_pyg_graph(inp)
                tg = TestGraph(domain="math_hard", llm_name=llm_name, decision_method="FinalRefer", pyg_data=fg)
                tasks.append((tg.arun(inp, 1), rec, fg, b * batch_size + idx))
            outs = await asyncio.gather(*[t[0] for t in tasks], return_exceptions=True)
            for out, (_, rec, fg, ridx) in zip(outs, tasks):
                if isinstance(out, Exception):
                    continue
                ans = out[0] if isinstance(out, list) and out else out
                if math_hard_is_correct(ans or "", rec["answer"]):
                    solved += 1
                    total_saved += 1
                    fp = os.path.join(out_dir, f"{prefix}_{ridx}_{mode}_{agent_num}_True.pt")
                    save_graph_with_features(fg, fp, {
                        "mode": mode, "agent_nums": agent_num, "is_correct": True, "question": rec["task"]
                    })
        print(f"[{prefix}] {mode}-{agent_num}: solved {solved}/{len(records)}")
    return total_saved


def train_stage(data_dir, pretrain, epochs, lr, batch_size, pretrained_ckpt=None):
    os.makedirs(MODEL_DIR, exist_ok=True)
    a = Args().update_args()
    a.dataset = "gsm8k"
    a.data_dir = COLD_START_DIR
    a.data_dir_ef = data_dir
    a.experiment_path = MODEL_DIR
    a.pretrain = pretrain
    a.epochs = epochs
    a.lr = lr
    a.batch_size = batch_size
    a.seed = 42
    a.model_name = "best_model.pth" if pretrain else "ef_best_model.pth"

    ds, _ = gdata.load_graph_dataset(a, pretrain=pretrain)
    role_to_id, id_to_role = ds.role_to_id, ds.id_to_role
    a.role_mapping = role_to_id
    a.id_to_role = id_to_role
    a.START_TOKEN_ID = len(role_to_id)
    a.END_TOKEN_ID = len(role_to_id) + 1

    stats = gdata.get_data_statistics(ds.graph_list)
    stats["num_node_labels"] = len(role_to_id) + 2
    stats["num_edge_labels"] = 1

    graphs = list(ds.graph_list)
    random.shuffle(graphs)
    split_n = max(1, int(len(graphs) * 0.85))
    tr_g = graphs[:split_n]
    va_g = graphs[split_n:] if split_n < len(graphs) else graphs[:1]

    dl_tr = torch.utils.data.DataLoader(gdata.GraphListDataset(tr_g, a), batch_size=batch_size, shuffle=True, collate_fn=lambda x: x)
    dl_va = torch.utils.data.DataLoader(gdata.GraphListDataset(va_g, a), batch_size=batch_size, shuffle=False, collate_fn=lambda x: x)

    if pretrain:
        cfg = {
            "role_mapping": role_to_id,
            "id_to_role": {str(k): v for k, v in id_to_role.items()},
            "START_TOKEN_ID": a.START_TOKEN_ID,
            "END_TOKEN_ID": a.END_TOKEN_ID,
            "dataset": "gsm8k",
            "data_dir": COLD_START_DIR,
            "data_statistics": stats,
        }
        with open(os.path.join(MODEL_DIR, "configuration.txt"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    model = ARGDesigner(a, stats).to(a.device)
    if pretrained_ckpt and os.path.exists(pretrained_ckpt):
        ckpt = torch.load(pretrained_ckpt, map_location=a.device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
    train(a, model, dl_tr, dl_va)


async def eval_arg_designer(dataset_name, records, llm_name, eval_batch_size=8, ef=True):
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()
    model = load_model(MODEL_DIR, ef=ef)
    model.eval()
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    t0 = time.time()
    solved = 0
    nodes_list, edges_list = [], []
    num_batches = math.ceil(len(records) / eval_batch_size)
    for b in tqdm(range(num_batches), desc=f"ARG-Designer-{dataset_name}"):
        batch = records[b * eval_batch_size : (b + 1) * eval_batch_size]
        tasks = []
        for idx, rec in enumerate(batch):
            emb = torch.tensor(sm.encode(rec["task"]), device=model.args.device).float()
            g = generate_graph(model, emb, ROLE_DESCRIPTION, b * eval_batch_size + idx)[0]
            nodes_list.append(g.number_of_nodes())
            edges_list.append(g.number_of_edges())
            pyg = convert_to_pyg_graph(g, rec["task"])
            tg = TestGraph(domain="math_hard", llm_name=llm_name, decision_method="FinalRefer", pyg_data=pyg)
            tasks.append((tg.arun({"task": rec["task"]}, 1), rec))
        outs = await asyncio.gather(*[t[0] for t in tasks], return_exceptions=True)
        for out, (_, rec) in zip(outs, tasks):
            if isinstance(out, Exception):
                continue
            ans = out[0] if isinstance(out, list) and out else out
            if math_hard_is_correct(ans or "", rec["answer"]):
                solved += 1

    p_tok = int(PromptTokens.instance().value)
    c_tok = int(CompletionTokens.instance().value)
    res = {
        "dataset": dataset_name,
        "method": "ARG-Designer",
        "llm_name": llm_name,
        "total_tasks": len(records),
        "solved_tasks": solved,
        "accuracy": round(solved / len(records) * 100.0, 2),
        "avg_nodes": round(sum(nodes_list) / len(nodes_list), 2) if nodes_list else 0,
        "avg_edges": round(sum(edges_list) / len(edges_list), 2) if edges_list else 0,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": p_tok + c_tok,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print("[RESULT]", json.dumps(res, ensure_ascii=False))
    with open(SUMMARY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm_name", default="qwen-flash")
    parser.add_argument("--mode", choices=["baselines", "arg_designer", "eval_only", "eval_math500_only", "all"], default="all")
    args = parser.parse_args()

    set_seed(42)
    os.makedirs(os.path.dirname(SPLIT_FILE), exist_ok=True)

    m500_l5 = math_hard_data_process(JSONLReader.parse_file(os.path.join(REPO_ROOT, "datasets", "math_hard", "math500_l5.jsonl")))
    aime25 = math_hard_data_process(JSONLReader.parse_file(os.path.join(REPO_ROOT, "datasets", "math_hard", "aime2025.jsonl")))

    # Fixed split: first 40 for train (16 cold-start + 24 finetune), remaining 94 for test
    if os.path.exists(SPLIT_FILE):
        with open(SPLIT_FILE, "r", encoding="utf-8") as f:
            split = json.load(f)
    else:
        train_idx = list(range(40))
        test_idx = list(range(40, len(m500_l5)))
        shuffled = train_idx.copy()
        random.shuffle(shuffled)
        split = {
            "base_tasks_indices": shuffled[:16],
            "finetune_tasks_indices": shuffled[16:],
            "test_indices": test_idx,
        }
        with open(SPLIT_FILE, "w", encoding="utf-8") as f:
            json.dump(split, f, indent=2)

    base_ds = [m500_l5[i] for i in split["base_tasks_indices"]]
    ft_ds = [m500_l5[i] for i in split["finetune_tasks_indices"]]
    test_m500 = [m500_l5[i] for i in split["test_indices"]]

    if args.mode in ("baselines", "all"):
        for method in ("vanilla", "cot"):
            await run_single_baseline("math500_l5", test_m500, method, args.llm_name, concurrency=8)
            await run_single_baseline("aime2025", aime25, method, args.llm_name, concurrency=8)

    if args.mode in ("arg_designer", "all"):
        # Stage 1: Cold start on 16 tasks with complex configs
        complex_configs = [("FullConnected", 3), ("FullConnected", 4), ("Mesh", 4)]
        await run_graph_collection(base_ds, complex_configs, COLD_START_DIR, args.llm_name, batch_size=4, prefix="cs")

        # Stage 2a: Pretrain
        train_stage(COLD_START_DIR, pretrain=True, epochs=80, lr=1e-4, batch_size=4)

        # Stage 2b: Simple configs on 24 finetune tasks + replay
        simple_configs = [("Chain", 2), ("Chain", 3), ("Star", 3), ("Chain", 4)]
        await run_graph_collection(ft_ds, simple_configs, FINETUNE_DATA_DIR, args.llm_name, batch_size=4, prefix="ft")
        # Copy replay data from cold start
        import shutil
        cs_files = [f for f in os.listdir(COLD_START_DIR) if f.endswith(".pt")]
        for fn in random.sample(cs_files, max(1, int(len(cs_files) * 0.3))):
            shutil.copy(os.path.join(COLD_START_DIR, fn), os.path.join(FINETUNE_DATA_DIR, fn))

        # Stage 2c: Finetune
        train_stage(
            FINETUNE_DATA_DIR,
            pretrain=False,
            epochs=80,
            lr=5e-5,
            batch_size=4,
            pretrained_ckpt=os.path.join(MODEL_DIR, "best_model.pth"),
        )

        # Stage 3: Evaluate on AIME 2025 (30 zero-shot) & MATH-500 Level 5 (94 test)
        await eval_arg_designer("aime2025", aime25, args.llm_name, eval_batch_size=8, ef=True)
        await eval_arg_designer("math500_l5", test_m500, args.llm_name, eval_batch_size=8, ef=True)

    if args.mode == "eval_only":
        await eval_arg_designer("aime2025", aime25, args.llm_name, eval_batch_size=8, ef=True)
        await eval_arg_designer("math500_l5", test_m500, args.llm_name, eval_batch_size=8, ef=True)

    if args.mode == "eval_math500_only":
        await eval_arg_designer("math500_l5_fixed", test_m500, args.llm_name, eval_batch_size=8, ef=True)


if __name__ == "__main__":
    asyncio.run(main())
