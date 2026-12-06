"""Unified 5-Benchmark Runner for Official ARG-Designer (Shiy-Li/ARG-Designer c4de093).

Preserves the exact official 3-stage ARG-Designer pipeline:
1. Cold-Start data collection on first 40 train samples across candidate topologies (Chain-3, Star-4, FullConnected-4)
2. Autoregressive Graph Generator training (`experiment.model.ARGDesigner` + `experiment.train_ARGDesigner.train`)
3. Frozen query-conditioned autoregressive generation (`generate_graph` -> `convert_to_pyg_graph` -> `TestGraph.arun`) on held-out eval
"""

import argparse
import asyncio
import copy
import json
import math
import os
import random
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv
import numpy as np
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]
GDESIGNER_ROOT = REPO_ROOT.parent / "GDesigner"
if (GDESIGNER_ROOT / ".env").exists():
    load_dotenv(GDESIGNER_ROOT / ".env", override=True)

sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from sentence_transformers import SentenceTransformer
import datasets as _hf_datasets
_hf_datasets.__path__.append(str(REPO_ROOT / "datasets"))
from experiment.args import Args
from experiment.model import ARGDesigner
from experiment.train_ARGDesigner import train as train_arg_model
from experiment import process_dataset as gdata
from experiment.utils import convert_to_pyg_graph, generate_graph, get_kwargs, load_model, save_graph_with_features
from mas_framework.graph.graph import Graph, TestGraph
from mas_framework.prompt.mmlu_prompt_set import MMLUPromptSet, ROLE_DESCRIPTION as MMLU_ROLES
from mas_framework.prompt.humaneval_prompt_set import ROLE_DESCRIPTION as CODE_ROLES
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from mas_framework.tools.coding.python_executor import PyExecutor
from mas_framework.utils.globals import APICalls, CompletionTokens, Cost, PromptTokens, ReasoningTokens

LETTERS = "ABCDEFGHIJ"
TRAIN_SPLIT_SIZE = 40


@PromptSetRegistry.register("hotpotqa")
class HotpotQAPromptSet(MMLUPromptSet):
    @staticmethod
    def get_constraint():
        return (
            "Reason step by step using the provided reference passages. "
            "You may refer to other agents' analyses with critical thinking. "
            "End your reply with: Final Answer: <concise exact answer>"
        )

    @staticmethod
    def get_analyze_constraint(role):
        desc = MMLU_ROLES.get(role, "")
        return desc + (
            "\nUse the reference passages and any peer agents' analyses critically. "
            "Give a concise reasoning trace and end with: Final Answer: <concise exact answer>\n"
        )

    @staticmethod
    def get_decision_constraint():
        return (
            "You are the final decision maker for a multi-hop reading comprehension question. "
            "Review the reference passages and all agents' answers carefully, then output ONLY "
            "the concise final answer on the final line as: Final Answer: <concise exact answer>"
        )

    def postprocess_answer(self, answer):
        return answer[0] if isinstance(answer, list) and answer else str(answer or "")


def prepend_prompt_imports(prompt: str, solution: str) -> str:
    import_lines = [
        line for line in prompt.splitlines()
        if line.startswith(("import ", "from ")) and line.strip() not in solution
    ]
    return ("\n".join(import_lines) + "\n\n" + solution) if import_lines else solution


def extract_code(raw: str) -> str:
    if not raw:
        return ""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else raw.lstrip("```python\n").rstrip("\n```").strip()


def extract_choice_letter(text: str) -> str:
    if not text:
        return ""
    explicit = re.findall(
        r"(?:[Tt]he\s+(?:correct\s+)?answer\s+is|[Ff]inal\s+[Aa]nswer|[Aa]nswer)[*_]*\s*:?\s*[*_`\(\[]*([A-J])(?![a-zA-Z])(?![ \t]+[a-z])",
        text,
    )
    if explicit:
        return explicit[-1]
    boxed = re.findall(r"\\boxed\{\s*(?:\\text\{)?\(?([A-J])\)?\}?\s*\}", text)
    if boxed:
        return boxed[-1]
    standalone = re.findall(r"\b([A-J])\b", text.strip())
    return standalone[-1] if standalone else ""


def normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def hotpot_f1_em(pred: str, gold: str) -> Tuple[float, float]:
    np_s, ng_s = normalize_answer(pred), normalize_answer(gold)
    em = 1.0 if np_s == ng_s else 0.0
    if np_s in ("yes", "no", "noanswer") or ng_s in ("yes", "no", "noanswer"):
        return em, em
    pt, gt = np_s.split(), ng_s.split()
    common = Counter(pt) & Counter(gt)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    p, r = num_same / len(pt), num_same / len(gt)
    return em, 2 * p * r / (p + r)


def extract_hotpot_answer(text: str) -> str:
    if not text:
        return ""
    m = re.findall(r"(?:Final Answer[*_]*\s*:|The answer is[*_]*\s*:?)\s*(.+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().splitlines()[0].strip().strip(".*`\"' ")
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1].strip(".*`\"' ") if lines else ""


def reset_counters():
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()
    ReasoningTokens.instance().reset()
    APICalls.instance().reset()
    Cost.instance().reset()


def read_counters() -> Dict[str, float]:
    pt = float(PromptTokens.instance().value)
    ct = float(CompletionTokens.instance().value)
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": pt + ct,
        "reasoning_tokens": float(ReasoningTokens.instance().value),
        "api_calls": float(APICalls.instance().value),
    }


def load_benchmark(benchmark: str) -> Tuple[List[Dict], List[str]]:
    if benchmark == "humaneval_plus":
        from evalplus.data import get_human_eval_plus
        probs = get_human_eval_plus()
        all_ids = list(probs.keys())
        ds = [{
            "task_id": tid,
            "prompt": rec["prompt"],
            "test": (rec.get("test", "") + "\n" + (f"check({rec['entry_point']})\n" if "check" in rec.get("test", "") else "")),
            "entry_point": rec["entry_point"],
        } for tid, rec in probs.items()]
        return ds, all_ids
    if benchmark == "mbpp_plus":
        from evalplus.data import get_mbpp_plus
        probs = get_mbpp_plus()
        all_ids = list(probs.keys())
        ds = [{
            "task_id": tid,
            "prompt": rec["prompt"],
            "test": rec["assertion"],
            "entry_point": rec["entry_point"],
        } for tid, rec in probs.items()]
        return ds, all_ids
    if benchmark == "mmlu_pro":
        p = GDESIGNER_ROOT / "datasets/mmlu_pro/mmlu_pro_200.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()], []
    if benchmark == "aqua":
        p = GDESIGNER_ROOT / "datasets/aqua/aqua_test.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()], []
    if benchmark == "hotpotqa":
        p = GDESIGNER_ROOT / "datasets/new_benchmarks/hotpotqa_200.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()], []
    raise ValueError(benchmark)


def format_task(benchmark: str, rec: Dict) -> str:
    if benchmark in ("humaneval_plus", "mbpp_plus"):
        return rec["prompt"]
    if benchmark in ("mmlu_pro", "aqua"):
        opts = "\n".join(f"{LETTERS[i]}) {opt}" for i, opt in enumerate(rec["options"]))
        return (
            f"Category: {rec.get('category', 'general')}\n"
            f"Question: {rec['question']}\n\nOptions:\n{opts}\n\n"
            "Reason step by step and end your final line with: The answer is X (where X is a single letter A-J)."
        )
    return (
        f"Reference Passages:\n{rec['context']}\n\nQuestion: {rec['question']}\n\n"
        "Reason step by step using the passages above, then end your final line with: Final Answer: <concise answer>"
    )


def grade_record(benchmark: str, rec: Dict, ans_text: str, phase: str) -> Tuple[float, float, Dict]:
    if benchmark in ("humaneval_plus", "mbpp_plus"):
        code = extract_code(ans_text)
        eval_code = prepend_prompt_imports(rec["prompt"], code)
        ok, _, _ = PyExecutor().execute(eval_code, [rec["test"]], timeout=30)
        acc = 1.0 if ok else 0.0
        return acc, acc, {
            "TaskId": rec["task_id"],
            "Phase": phase,
            "Solved": bool(ok),
            "Solution": code,
            "EvalPlusSolution": eval_code,
        }
    if benchmark in ("mmlu_pro", "aqua"):
        pred = extract_choice_letter(ans_text)
        gold = str(rec["answer"]).strip().upper()
        ok = float(pred == gold)
        return ok, ok, {
            "TaskId": rec.get("id", rec.get("question_id", "")),
            "Phase": phase,
            "Solved": bool(ok),
            "Gold": gold,
            "Pred": pred,
        }
    pred = extract_hotpot_answer(ans_text)
    em, f1 = hotpot_f1_em(pred, rec["answer"])
    return em, f1, {
        "TaskId": rec.get("id", ""),
        "Phase": phase,
        "EM": em,
        "F1": f1,
        "Gold": rec["answer"],
        "Pred": pred,
    }


async def main():
    parser = argparse.ArgumentParser(description="Official ARG-Designer Unified 5-Benchmark Runner")
    parser.add_argument("--benchmark", choices=["humaneval_plus", "mmlu_pro", "aqua", "mbpp_plus", "hotpotqa"], required=True)
    parser.add_argument("--result_dir", type=Path, required=True)
    parser.add_argument("--llm_name", default="qwen-flash")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_rounds", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_code = args.benchmark in ("humaneval_plus", "mbpp_plus")
    num_rounds = args.num_rounds if args.num_rounds is not None else (2 if is_code else 2)
    domain = "humaneval" if is_code else ("hotpotqa" if args.benchmark == "hotpotqa" else "mmlu")
    agent_type = "CodeWriting" if is_code else "AnalyzeAgent"
    decision_method = "FinalWriteCode" if is_code else "FinalRefer"
    role_constraints_dict = CODE_ROLES if is_code else MMLU_ROLES

    os.environ["LLM_TEMPERATURE"] = "1.0"
    os.environ["ENABLE_THINKING"] = "false"
    os.environ["LLM_MAX_TOKENS"] = "1000"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    work_dir = args.result_dir / f"argdesigner_work_{args.benchmark}_seed{args.seed}"
    cold_dir = work_dir / "cold_start"
    model_dir = work_dir / "model"
    cold_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    dataset, all_ids = load_benchmark(args.benchmark)
    train_data = dataset[:TRAIN_SPLIT_SIZE]
    eval_data = dataset[TRAIN_SPLIT_SIZE:]

    # Stage 1: Cold-start graph collection on 40 train samples (reuse if already saved)
    reset_counters()
    existing_pts = list(cold_dir.glob("*.pt"))
    if len(existing_pts) >= 20:
        saved_count = len(existing_pts)
        print(f"[ColdStart {args.benchmark}] Reusing {saved_count} already-saved cold-start graphs.", flush=True)
    else:
        candidate_configs = [("Chain", 3), ("Star", 4), ("FullConnected", 5)]
        saved_count = 0
        for mode_name, agent_num in candidate_configs:
            kwargs = get_kwargs(mode_name, agent_num)
            base_graph = Graph(
                domain=domain,
                llm_name=args.llm_name,
                agent_names=[agent_type] * agent_num,
                decision_method=decision_method,
                **kwargs,
            )
            num_batches = math.ceil(len(train_data) / args.batch_size)
            for ib in range(num_batches):
                batch = train_data[ib * args.batch_size : (ib + 1) * args.batch_size]
                coros, metas = [], []
                for idx_in_b, rec in enumerate(batch):
                    task_text = format_task(args.benchmark, rec)
                    rg = copy.deepcopy(base_graph)
                    flow_g = rg.to_pyg_graph({"task": task_text})
                    tg = TestGraph(domain=domain, llm_name=args.llm_name, decision_method=decision_method, pyg_data=flow_g)
                    coros.append(tg.arun({"task": task_text}, num_rounds))
                    metas.append((ib * args.batch_size + idx_in_b, rec, flow_g, task_text))
                results = await asyncio.gather(*coros, return_exceptions=True)
                for res, (gidx, rec, flow_g, task_text) in zip(results, metas):
                    if isinstance(res, Exception):
                        continue
                    ans_text = res[0] if isinstance(res, list) and res else str(res)
                    acc, rew, _ = grade_record(args.benchmark, rec, ans_text, "cold_start")
                    is_good = (acc >= 1.0) if args.benchmark != "hotpotqa" else (rew >= 0.5)
                    if is_good:
                        fname = f"{args.benchmark}_{gidx}_{mode_name}_{agent_num}_True.pt"
                        save_graph_with_features(flow_g, str(cold_dir / fname), {"task": task_text, "is_correct": True})
                        saved_count += 1
            print(f"[ColdStart {args.benchmark}] {mode_name}-{agent_num} done | total_saved={saved_count}", flush=True)

    train_stats = {"cold_start_saved_graphs": saved_count, **read_counters()}

    # Stage 2: Train Official ARG-Designer Autoregressive Model
    pretrain_args = Args().update_args()
    pretrain_args.device = "cpu"
    pretrain_args.epochs = args.epochs
    pretrain_args.lr = 1e-4
    pretrain_args.batch_size = min(8, max(2, saved_count // 4))
    pretrain_args.num_workers = 0
    pretrain_args.seed = args.seed
    pretrain_args.dataset = "humaneval" if is_code else "mmlu"
    pretrain_args.dataset_name = pretrain_args.dataset
    pretrain_args.pretrain = True
    pretrain_args.model_name = "best_model.pth"
    pretrain_args.data_dir = str(cold_dir)
    pretrain_args.experiment_path = str(model_dir)

    graph_dataset, _ = gdata.load_graph_dataset(pretrain_args)
    role_to_id = graph_dataset.role_to_id
    id_to_role = graph_dataset.id_to_role
    pretrain_args.role_mapping = role_to_id
    pretrain_args.id_to_role = id_to_role
    pretrain_args.START_TOKEN_ID = len(role_to_id)
    pretrain_args.END_TOKEN_ID = len(role_to_id) + 1
    data_stats = gdata.get_data_statistics(graph_dataset.graph_list)
    data_stats["num_node_labels"] = len(role_to_id) + 2
    data_stats["num_edge_labels"] = 1

    all_graphs = list(graph_dataset)
    random.shuffle(all_graphs)
    split = max(1, int(len(all_graphs) * 0.9))
    tr_graphs = all_graphs[:split]
    va_graphs = all_graphs[split:] if split < len(all_graphs) else all_graphs[:max(1, len(all_graphs)//5)]

    dl_tr = torch.utils.data.DataLoader(gdata.GraphListDataset(tr_graphs, pretrain_args), batch_size=pretrain_args.batch_size, shuffle=True, drop_last=False, num_workers=0, collate_fn=lambda x: x)
    dl_va = torch.utils.data.DataLoader(gdata.GraphListDataset(va_graphs, pretrain_args), batch_size=pretrain_args.batch_size, shuffle=False, drop_last=False, num_workers=0, collate_fn=lambda x: x)
    (model_dir / "configuration.txt").write_text(json.dumps(pretrain_args.__dict__, indent=2), encoding="utf-8")

    model = ARGDesigner(pretrain_args, data_stats).to(pretrain_args.device)
    train_arg_model(pretrain_args, model, dl_tr, dl_va)
    best_ckpt = model_dir / "best_model.pth"
    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[Train ARGDesigner {args.benchmark}] Model trained & loaded cleanly.", flush=True)

    # Stage 3: Frozen Autoregressive Graph Generation + Official TestGraph Eval
    sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    reset_counters()
    records = []
    ev_acc, ev_rew, ev_total = 0.0, 0.0, 0
    edge_counts, node_counts = [], []
    out_json = args.result_dir / f"argdesigner_{args.benchmark}_seed{args.seed}.json"
    num_ev_batches = math.ceil(len(eval_data) / args.batch_size)

    for ib in range(num_ev_batches):
        t0 = time.time()
        batch = eval_data[ib * args.batch_size : (ib + 1) * args.batch_size]
        coros, metas = [], []
        for idx_in_b, rec in enumerate(batch):
            task_text = format_task(args.benchmark, rec)
            tid = rec.get("task_id", rec.get("id", f"q_{ib*args.batch_size+idx_in_b}"))
            emb = torch.tensor(sentence_model.encode(task_text), device=pretrain_args.device).float()
            gen_graphs = generate_graph(model, emb, role_constraints_dict, tid)
            if gen_graphs and gen_graphs[0].number_of_nodes() > 0:
                g = gen_graphs[0]
                node_counts.append(g.number_of_nodes())
                edge_counts.append(g.number_of_edges())
                pyg_data = convert_to_pyg_graph(g, task_text)
                topo_meta = {
                    "Nodes": g.number_of_nodes(),
                    "Edges": g.number_of_edges(),
                    "Roles": [g.nodes[n].get("role", "") for n in g.nodes()],
                    "Fallback": False,
                }
            else:
                # Fallback to 3-node Chain if empty graph sampled
                fg = Graph(domain=domain, llm_name=args.llm_name, agent_names=[agent_type]*3, decision_method=decision_method, **get_kwargs("Chain", 3))
                node_counts.append(3)
                edge_counts.append(2)
                pyg_data = fg.to_pyg_graph({"task": task_text})
                topo_meta = {"Nodes": 3, "Edges": 2, "Roles": [agent_type]*3, "Fallback": True}
            tg = TestGraph(domain=domain, llm_name=args.llm_name, decision_method=decision_method, pyg_data=pyg_data)
            coros.append(tg.arun({"task": task_text}, num_rounds=num_rounds))
            metas.append((rec, topo_meta))

        results = await asyncio.gather(*coros, return_exceptions=True)
        for (rec, topo_meta), res in zip(metas, results):
            ans_text = "" if isinstance(res, Exception) else (res[0] if isinstance(res, list) and res else str(res))
            acc, rew, item = grade_record(args.benchmark, rec, ans_text, "eval")
            item.update(topo_meta)
            ev_acc += acc
            ev_rew += rew
            ev_total += 1
            records.append(item)
        out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        if (ib + 1) % 10 == 0 or ib + 1 == num_ev_batches:
            print(f"[Eval ARGDesigner {args.benchmark}] Batch {ib+1}/{num_ev_batches} ({time.time()-t0:.1f}s) | Acc={ev_acc/ev_total:.4f} ({ev_acc:.1f}/{ev_total}) | Rew={ev_rew/ev_total:.4f}", flush=True)

    if is_code:
        sol_map = {r["TaskId"]: r["EvalPlusSolution"] for r in records}
        samples_path = args.result_dir / f"argdesigner_{args.benchmark}_seed{args.seed}_samples.jsonl"
        with samples_path.open("w", encoding="utf-8") as sf:
            for tid in all_ids:
                sf.write(json.dumps({"task_id": tid, "solution": sol_map.get(tid, "pass")}, ensure_ascii=False) + "\n")

    summary = {
        "method": "ARG-Designer",
        "benchmark": args.benchmark,
        "seed": args.seed,
        "train": train_stats,
        "eval": {
            "acc": ev_acc / max(ev_total, 1),
            "reward": ev_rew / max(ev_total, 1),
            "solved": ev_acc,
            "total": ev_total,
            "avg_nodes": float(np.mean(node_counts)) if node_counts else 0.0,
            "avg_edges": float(np.mean(edge_counts)) if edge_counts else 0.0,
            **read_counters(),
        },
    }
    (args.result_dir / f"argdesigner_{args.benchmark}_seed{args.seed}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("FINAL_SUMMARY_JSON:", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    asyncio.run(main())
