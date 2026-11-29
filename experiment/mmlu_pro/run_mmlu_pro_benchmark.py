import argparse
import asyncio
import copy
import json
import math
import os
import pickle
import random
import re
import shutil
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
from mas_framework.prompt.hard_benchmarks_prompt_set import MMLU_PRO_ROLES
from mas_framework.tools.reader.readers import JSONLReader
from mas_framework.utils.globals import PromptTokens, CompletionTokens

from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.train_ARGDesigner import train
from experiment.utils import get_kwargs, save_graph_with_features, load_model, generate_graph, convert_to_pyg_graph
from experiment import process_dataset as gdata


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COLD_START_DIR = os.path.join(REPO_ROOT, "experiment", "ColdStartData_mmlu_pro")
FINETUNE_DATA_DIR = os.path.join(REPO_ROOT, "experiment", "FinetuneData_mmlu_pro")
MODEL_DIR = os.path.join(REPO_ROOT, "experiment", "mmlu_pro", "output", "mmlu_pro_model")
SUMMARY_FILE = os.path.join(REPO_ROOT, "experiment", "mmlu_pro", "mmlu_pro_summary.jsonl")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_mmlu_pro_choice(text: str) -> str:
    if not text:
        return ""
    for pat in [
        r"(?:the\s+answer\s+is|final\s+answer\s*(?:is|:))\s*[:\-]?\s*\(?([A-J])\)?",
        r"\\boxed\{\s*([A-J])\s*\}",
        r"(?:option|choice)\s*([A-J])\b",
    ]:
        m = re.findall(pat, text, flags=re.IGNORECASE)
        if m:
            return m[-1].upper()
    m = re.findall(r"\b([A-J])\b", text)
    return m[-1].upper() if m else ""


def is_correct_choice(pred_raw: str, answer: str) -> bool:
    return extract_mmlu_pro_choice(pred_raw) == str(answer).strip().upper()


def load_mmlu_pro_records(path: str):
    raw = JSONLReader.parse_file(path)
    return [{"id": str(r["id"]), "task": r["question"], "answer": str(r["answer"]).strip().upper(), "category": r.get("category", "")} for r in raw]


async def run_single_baseline(records, method, llm_name, concurrency=8):
    llm = LLMRegistry.get(llm_name)
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()
    sem = asyncio.Semaphore(concurrency)

    async def solve(rec):
        q = rec["task"]
        if method == "vanilla":
            msgs = [
                {"role": "system", "content": "You are a helpful academic assistant. Answer the 10-option multiple-choice question directly in the format: The answer is <A-J>."},
                {"role": "user", "content": f"{q}\n\nGive your final answer directly in the format: The answer is <A-J>."},
            ]
        else:
            msgs = [
                {"role": "system", "content": "You are an expert across academic disciplines. Solve the 10-option multiple-choice question step by step and conclude with: The answer is <A-J>."},
                {"role": "user", "content": f"{q}\n\nLet's think step by step. End with: The answer is <A-J>."},
            ]
        async with sem:
            try:
                resp = await llm.agen(msgs)
            except Exception:
                resp = ""
        return is_correct_choice(resp or "", rec["answer"])

    t0 = time.time()
    solved = 0
    for coro in tqdm(asyncio.as_completed([solve(r) for r in records]), total=len(records), desc=f"mmlu_pro-{method}"):
        if await coro:
            solved += 1
    p_tok = int(PromptTokens.instance().value)
    c_tok = int(CompletionTokens.instance().value)
    res = {
        "dataset": "mmlu_pro_val70",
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


def ensure_role_embeddings():
    os.makedirs(COLD_START_DIR, exist_ok=True)
    emb_path = os.path.join(COLD_START_DIR, "precomputed_role_embeddings.pkl")
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embs = {r: torch.tensor(sm.encode(desc)).float() for r, desc in MMLU_PRO_ROLES.items()}
    with open(emb_path, "wb") as f:
        pickle.dump(embs, f)
    # Also ensure default mmlu fallback path exists for ARGDesigner.__init__
    fallback_dir = os.path.join(REPO_ROOT, "experiment", "ColdStartData_mmlu")
    os.makedirs(fallback_dir, exist_ok=True)
    shutil.copy(emb_path, os.path.join(fallback_dir, "precomputed_role_embeddings.pkl"))
    return emb_path


async def collect_graphs(records, configs, out_dir, llm_name, batch_size=4, prefix="mp"):
    os.makedirs(out_dir, exist_ok=True)
    roles = list(MMLU_PRO_ROLES.keys())
    saved = 0
    for mode, agent_num in configs:
        kwargs = get_kwargs(mode, agent_num)
        chosen = random.choices(roles, k=agent_num)
        kwargs["node_kwargs"] = [{"role": r, "constraint": MMLU_PRO_ROLES[r]} for r in chosen]
        graph = Graph(
            domain="mmlu_pro",
            llm_name=llm_name,
            agent_names=["AnalyzeAgent"] * agent_num,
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
                tg = TestGraph(domain="mmlu_pro", llm_name=llm_name, decision_method="FinalRefer", pyg_data=fg)
                tasks.append((tg.arun(inp, 1), rec, fg, b * batch_size + idx))
            outs = await asyncio.gather(*[t[0] for t in tasks], return_exceptions=True)
            for out, (_, rec, fg, ridx) in zip(outs, tasks):
                if isinstance(out, Exception):
                    continue
                ans = out[0] if isinstance(out, list) and out else out
                if is_correct_choice(ans or "", rec["answer"]):
                    solved += 1
                    saved += 1
                    fp = os.path.join(out_dir, f"{prefix}_{ridx}_{mode}_{agent_num}_True.pt")
                    save_graph_with_features(fg, fp, {
                        "mode": mode, "agent_nums": agent_num, "is_correct": True, "question": rec["task"]
                    })
        print(f"[{prefix}] {mode}-{agent_num}: solved {solved}/{len(records)}")
    return saved


def load_custom_nx_graphs(data_dir, role_to_id):
    import networkx as nx
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    emb_path = ensure_role_embeddings()
    with open(emb_path, "rb") as f:
        role_embs = pickle.load(f)

    graphs = []
    for fn in sorted(os.listdir(data_dir)):
        if not fn.endswith(".pt"):
            continue
        pyg = torch.load(os.path.join(data_dir, fn), weights_only=False)
        G = nx.DiGraph()
        q = getattr(pyg, "question", "")
        G.graph["task_embedding"] = torch.tensor(sm.encode(q)).float()
        G.graph["is_correct"] = True
        G.role_embeddings = {}
        for i, node_info in enumerate(pyg.x):
            role = node_info["role"]
            rid = role_to_id[role]
            G.add_node(i, label=rid, role=role)
            G.role_embeddings[i] = torch.tensor(role_embs[role]).float()
        edge_idx = pyg.edge_index.cpu().numpy()
        for u, v in zip(edge_idx[0], edge_idx[1]):
            G.add_edge(int(u), int(v), label=1)
        if nx.is_directed_acyclic_graph(G) and G.number_of_nodes() > 0:
            graphs.append(G)
    return graphs


def train_mmlu_pro_stage(data_dir, pretrain, epochs, lr, batch_size, pretrained_ckpt=None):
    os.makedirs(MODEL_DIR, exist_ok=True)
    roles = sorted(MMLU_PRO_ROLES.keys())
    role_to_id = {r: i for i, r in enumerate(roles)}
    id_to_role = {i: r for i, r in enumerate(roles)}

    a = Args().update_args()
    a.dataset = "mmlu"
    a.data_dir = COLD_START_DIR
    a.experiment_path = MODEL_DIR
    a.pretrain = pretrain
    a.epochs = epochs
    a.lr = lr
    a.batch_size = batch_size
    a.seed = 42
    a.model_name = "best_model.pth" if pretrain else "ef_best_model.pth"
    a.role_mapping = role_to_id
    a.id_to_role = id_to_role
    a.START_TOKEN_ID = len(role_to_id)
    a.END_TOKEN_ID = len(role_to_id) + 1

    graphs = load_custom_nx_graphs(data_dir, role_to_id)
    stats = gdata.get_data_statistics(graphs)
    stats["num_node_labels"] = len(role_to_id) + 2
    stats["num_edge_labels"] = 1

    random.shuffle(graphs)
    sp = max(1, int(len(graphs) * 0.85))
    tr_g = graphs[:sp]
    va_g = graphs[sp:] if sp < len(graphs) else graphs[:1]

    dl_tr = torch.utils.data.DataLoader(gdata.GraphListDataset(tr_g, a), batch_size=batch_size, shuffle=True, collate_fn=lambda x: x)
    dl_va = torch.utils.data.DataLoader(gdata.GraphListDataset(va_g, a), batch_size=batch_size, shuffle=False, collate_fn=lambda x: x)

    if pretrain:
        cfg = {
            "role_mapping": role_to_id,
            "id_to_role": {str(k): v for k, v in id_to_role.items()},
            "START_TOKEN_ID": a.START_TOKEN_ID,
            "END_TOKEN_ID": a.END_TOKEN_ID,
            "dataset": "mmlu",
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


async def eval_arg_designer(records, llm_name, eval_batch_size=8, ef=True):
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()
    model = load_model(MODEL_DIR, ef=ef)
    model.eval()
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    t0 = time.time()
    solved = 0
    nodes_list, edges_list = [], []
    num_batches = math.ceil(len(records) / eval_batch_size)
    for b in tqdm(range(num_batches), desc="ARG-Designer-mmlu_pro"):
        batch = records[b * eval_batch_size : (b + 1) * eval_batch_size]
        tasks = []
        for idx, rec in enumerate(batch):
            emb = torch.tensor(sm.encode(rec["task"]), device=model.args.device).float()
            g = generate_graph(model, emb, MMLU_PRO_ROLES, b * eval_batch_size + idx)[0]
            nodes_list.append(g.number_of_nodes())
            edges_list.append(g.number_of_edges())
            pyg = convert_to_pyg_graph(g, rec["task"])
            tg = TestGraph(domain="mmlu_pro", llm_name=llm_name, decision_method="FinalRefer", pyg_data=pyg)
            tasks.append((tg.arun({"task": rec["task"]}, 1), rec))
        outs = await asyncio.gather(*[t[0] for t in tasks], return_exceptions=True)
        for out, (_, rec) in zip(outs, tasks):
            if isinstance(out, Exception):
                continue
            ans = out[0] if isinstance(out, list) and out else out
            if is_correct_choice(ans or "", rec["answer"]):
                solved += 1

    p_tok = int(PromptTokens.instance().value)
    c_tok = int(CompletionTokens.instance().value)
    res = {
        "dataset": "mmlu_pro_val70",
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
    parser.add_argument("--mode", choices=["baselines", "arg_designer", "all"], default="all")
    parser.add_argument("--skip_cs", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    os.makedirs(os.path.dirname(SUMMARY_FILE), exist_ok=True)
    ensure_role_embeddings()

    train40 = load_mmlu_pro_records(os.path.join(REPO_ROOT, "datasets", "mmlu_pro", "mmlu_pro_train40.jsonl"))
    val70 = load_mmlu_pro_records(os.path.join(REPO_ROOT, "datasets", "mmlu_pro", "mmlu_pro_val70.jsonl"))

    base_ds = train40[:16]
    ft_ds = train40[16:]

    if args.mode in ("baselines", "all"):
        for method in ("vanilla", "cot"):
            await run_single_baseline(val70, method, args.llm_name, concurrency=8)

    if args.mode in ("arg_designer", "all"):
        if not args.skip_cs:
            await collect_graphs(base_ds, [("FullConnected", 3), ("FullConnected", 4), ("Mesh", 4)], COLD_START_DIR, args.llm_name, batch_size=4, prefix="cs")
        train_mmlu_pro_stage(COLD_START_DIR, pretrain=True, epochs=80, lr=1e-4, batch_size=4)

        await collect_graphs(ft_ds, [("Chain", 2), ("Chain", 3), ("Star", 3), ("Chain", 4)], FINETUNE_DATA_DIR, args.llm_name, batch_size=4, prefix="ft")
        cs_files = [f for f in os.listdir(COLD_START_DIR) if f.endswith(".pt")]
        for fn in random.sample(cs_files, max(1, int(len(cs_files) * 0.3))):
            shutil.copy(os.path.join(COLD_START_DIR, fn), os.path.join(FINETUNE_DATA_DIR, fn))

        train_mmlu_pro_stage(FINETUNE_DATA_DIR, pretrain=False, epochs=80, lr=5e-5, batch_size=4, pretrained_ckpt=os.path.join(MODEL_DIR, "best_model.pth"))
        await eval_arg_designer(val70, args.llm_name, eval_batch_size=8, ef=True)


if __name__ == "__main__":
    asyncio.run(main())
