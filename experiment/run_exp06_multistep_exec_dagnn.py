"""Zero-API Multi-Step Execution Graph Controller (Exec-DAGNN + Exec-OrthoCov + LambdaAdaLN).

Trains and evaluates a unified multi-step neural controller on cached 5-domain EXP-05 trajectories
(200 train/val tasks, 996 held-out test tasks; 0 cloud API calls).

Core Neural Modules (all cleanly ablatable in a 4-row ablation table):
  - Module A (Exec-DAGNN): Signed bidirectional DAG encoder over support (agree) & conflict (disagree)
    edges among executed experts at steps t in {1, 2, 3}.
  - Module B (Exec-OrthoCov): Tikhonov-damped orthogonal semantic residual of each expert's rationale
    against prior / peer rationales + task-rationale alignment.
  - Module C (LambdaAdaLN): Sinusoidal budget-weight lambda conditioning via AdaLN-Zero across GNN
    layers and decision heads for single-model Pareto control over lambda in [0, 0.20].

Jointly learns:
  1. Multi-step continuation/stopping Q-policy (STOP / EXPAND / VERIFY) via exact Bellman Q*_lambda.
  2. Multi-node expert credibility scoring (breaking ties & resolving conflicts at t=2, 3).
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.run_exec_mu_arg_5domain import get_embed_text, load_benchmark, make_task_id
from experiment.run_pilot_stage_a import MMLU_ROLES
from prefix_mu_arg.data_utils import group_split_by_task_id
from prefix_mu_arg.exec_mu_arg import (
    ACTION_PARALLEL,
    ACTION_STOP,
    ACTION_VERIFY,
    COGNITIVE_HELPER_ROLES,
    compute_exec_orthocov_residual,
    extract_lp_vector,
)
from prefix_mu_arg.model import FDAGNNEncoder, FrozenMiniLMTokenEncoder, LambdaAdaLN, _sinusoidal_lambda_encoding

BENCHES = ["hotpotqa", "mmlu_pro", "aqua", "humaneval_plus", "mbpp_plus"]
LAM_TRAIN_GRID = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
LAM_EVAL_GRID = [0.0, 0.02, 0.05, 0.10, 0.20]


def compute_loo_orthocov_residuals(resp_embs_unit: Sequence[torch.Tensor], eta: float = 1e-3) -> List[float]:
    """Leave-one-out orthogonal residual for each node i vs all other nodes j != i."""
    t = len(resp_embs_unit)
    if t <= 1:
        return [1.0] * t
    out: List[float] = []
    for i in range(t):
        others = [resp_embs_unit[j].float() for j in range(t) if j != i]
        prior = torch.stack(others, dim=0)
        cur = resp_embs_unit[i].float()
        k = prior.shape[0]
        gram = prior @ prior.T + eta * torch.eye(k, dtype=prior.dtype, device=prior.device)
        coeff = torch.linalg.solve(gram, prior @ cur)
        proj = prior.T @ coeff
        res = torch.linalg.norm(cur - proj).item()
        out.append(float(max(0.0, min(1.0, res))))
    return out


def build_signed_edges(norm_preds: Sequence[str], resp_embs_unit: Sequence[torch.Tensor], is_code: bool) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Construct support (agree) and conflict (disagree) directed edges (u < v)."""
    t = len(norm_preds)
    sup_edges: List[Tuple[int, int]] = []
    con_edges: List[Tuple[int, int]] = []
    for u in range(t):
        for v in range(u + 1, t):
            if is_code:
                # For code, exact normalized match OR very high semantic similarity (>0.92) counts as support
                sim = float(torch.dot(resp_embs_unit[u].float(), resp_embs_unit[v].float()).item())
                agree = (norm_preds[u] == norm_preds[v]) or (sim > 0.92)
            else:
                agree = bool(norm_preds[u]) and (norm_preds[u] == norm_preds[v])
            if agree:
                sup_edges.append((u, v))
            else:
                con_edges.append((u, v))
    return sup_edges, con_edges


@dataclass
class StepGraphData:
    step_t: int  # 1, 2, or 3
    task_emb: torch.Tensor  # [384]
    role_embs: torch.Tensor  # [t, 384]
    resp_embs: torch.Tensor  # [t, 384]
    lp_vecs: torch.Tensor  # [t, 6]
    ortho_node_feats: torch.Tensor  # [t, 3] = (seq_delta_i, loo_delta_i, task_sim_i)
    sup_edges: List[Tuple[int, int]]
    con_edges: List[Tuple[int, int]]
    graph_stats: torch.Tensor  # [6] = (t/3, agree_ratio, is_unanimous, num_unique/t, cum_tok/c_ref, has_ver3)
    node_scores: List[float]  # ground-truth score for each executed node [0..t-1]
    cum_tokens: int
    ver_score: Optional[float]
    ver_tokens: Optional[int]
    maj_score: float  # baseline majority/confidence-weighted vote score at step t


@dataclass
class TaskTrajectory:
    benchmark: str
    task_id: str
    c_ref: float
    steps: List[StepGraphData]  # length 3 (t=1, 2, 3)


def majority_or_conf_score(nodes: Sequence[Dict[str, Any]]) -> float:
    """Standard confidence-weighted majority vote score without neural network."""
    weights: Dict[str, float] = {}
    best_sc: Dict[str, Tuple[float, float]] = {}
    for n in nodes:
        k = n["norm_pred"] if n["norm_pred"] else "__EMPTY__"
        w = math.exp(max(float(n["lp_stats"]["ans_lp"]), -5.0))
        weights[k] = weights.get(k, 0.0) + w
        lp = float(n["lp_stats"]["ans_lp"])
        if k not in best_sc or lp > best_sc[k][0]:
            best_sc[k] = (lp, float(n["score"]))
    top_k = max(weights.items(), key=lambda kv: kv[1])[0]
    return best_sc[top_k][1]


def load_or_build_embeddings(cache_path: Path) -> Dict[str, Any]:
    """Encode all 1,196 tasks + 3,588 responses + 5 role descriptions once locally (0 API calls)."""
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print(f"[Cache] Computing local FrozenMiniLM embeddings for 5 domains -> {cache_path} ...")
    t0 = time.time()
    encoder = FrozenMiniLMTokenEncoder()

    role_descs = {"Knowlegable Expert": MMLU_ROLES["Knowlegable Expert"], **COGNITIVE_HELPER_ROLES}
    role_names = list(role_descs.keys())
    role_texts = [f"{rn}: {role_descs[rn].strip()}" for rn in role_names]
    role_embs_mat = encoder.encode_role_descriptions(role_texts).cpu()
    role_map = {rn: role_embs_mat[i] for i, rn in enumerate(role_names)}

    task_embs: Dict[str, torch.Tensor] = {}
    resp_embs: Dict[str, List[torch.Tensor]] = {}

    for b in BENCHES:
        ds, _ = load_benchmark(b)
        pools = {
            json.loads(l)["task_id"]: json.loads(l)
            for l in (REPO_ROOT / f"results/exp05_cascade/{b}/cascade_pools.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        t_ids: List[str] = []
        t_texts: List[str] = []
        r_texts: List[str] = []
        for i, rec in enumerate(ds):
            tid = make_task_id(b, rec, i)
            if tid not in pools:
                continue
            t_ids.append(tid)
            t_texts.append(get_embed_text(b, rec)[:1000])
            for n in pools[tid]["nodes"]:
                r_texts.append((n["text"] or "")[:1000])

        # Batch encode with SentenceTransformer (fast!)
        t_mat = encoder.encode_role_descriptions(t_texts).cpu()
        r_mat = encoder.encode_role_descriptions(r_texts).cpu()
        for idx, tid in enumerate(t_ids):
            key = f"{b}::{tid}"
            task_embs[key] = t_mat[idx]
            resp_embs[key] = [r_mat[idx * 3 + k] for k in range(3)]
        print(f"  encoded {b}: {len(t_ids)} tasks ({time.time() - t0:.1f}s)")

    payload = {"role_map": role_map, "task_embs": task_embs, "resp_embs": resp_embs}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(f"[Cache] Saved local embeddings in {time.time() - t0:.1f}s.")
    return payload


def build_trajectories(emb_cache: Dict[str, Any]) -> Tuple[List[TaskTrajectory], List[TaskTrajectory], Dict[str, List[TaskTrajectory]], Dict[str, float]]:
    """Build train (160), val (40), and per-domain held-out test (996) trajectories."""
    role_map = emb_cache["role_map"]
    task_embs = emb_cache["task_embs"]
    resp_embs = emb_cache["resp_embs"]

    train_trajs: List[TaskTrajectory] = []
    val_trajs: List[TaskTrajectory] = []
    test_by_domain: Dict[str, List[TaskTrajectory]] = {}
    c_ref_by_domain: Dict[str, float] = {}

    for b in BENCHES:
        ds, _ = load_benchmark(b)
        is_code = b in ("humaneval_plus", "mbpp_plus")
        pools = {
            json.loads(l)["task_id"]: json.loads(l)
            for l in (REPO_ROOT / f"results/exp05_cascade/{b}/cascade_pools.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        tv_items = [{"task_id": make_task_id(b, r, i)} for i, r in enumerate(ds[:40])]
        tr_items, va_items = group_split_by_task_id(tv_items, val_ratio=0.2, seed=42)
        te_items = [{"task_id": make_task_id(b, r, 40 + i)} for i, r in enumerate(ds[40:])]

        # c_ref = mean 3-node + ver3 cost on train/val split (same scale as EXP-05)
        tv_costs = []
        for x in tv_items:
            p = pools[x["task_id"]]
            tok = sum(int(n["total_tokens"]) for n in p["nodes"])
            if p["ver3"] is not None:
                tok += int(p["ver3"]["total_tokens"])
            tv_costs.append(tok)
        c_ref = float(np.mean(tv_costs))
        c_ref_by_domain[b] = c_ref

        def make_traj(tid: str) -> TaskTrajectory:
            p = pools[tid]
            key = f"{b}::{tid}"
            t_emb = task_embs[key]
            t_unit = F.normalize(t_emb.unsqueeze(0), p=2, dim=-1).squeeze(0)
            r_list = resp_embs[key]
            r_units = [F.normalize(e.unsqueeze(0), p=2, dim=-1).squeeze(0) for e in r_list]
            nodes = p["nodes"]

            steps: List[StepGraphData] = []
            cum_tok = 0
            for t in (1, 2, 3):
                sub_nodes = nodes[:t]
                cum_tok += int(sub_nodes[-1]["total_tokens"])
                sub_roles = torch.stack([role_map.get(n["role_name"], role_map["Knowlegable Expert"]) for n in sub_nodes], dim=0)
                sub_resps = torch.stack(r_list[:t], dim=0)
                sub_units = r_units[:t]
                sub_lps = torch.stack([torch.from_numpy(extract_lp_vector(n["lp_stats"])) for n in sub_nodes], dim=0)
                norm_preds = [n["norm_pred"] for n in sub_nodes]

                sup_e, con_e = build_signed_edges(norm_preds, sub_units, is_code=is_code)
                # Sequential & LOO Exec-OrthoCov residuals
                seq_deltas = [compute_exec_orthocov_residual(sub_units[: i + 1]) for i in range(t)]
                loo_deltas = compute_loo_orthocov_residuals(sub_units)
                task_sims = [float(torch.dot(sub_units[i], t_unit).item()) for i in range(t)]
                ortho_feats = torch.tensor(
                    [[seq_deltas[i], loo_deltas[i], task_sims[i]] for i in range(t)], dtype=torch.float32
                )

                # Graph summary stats
                uniq = len(set(norm_preds))
                agree_ratio = (len(sup_e) / max(len(sup_e) + len(con_e), 1)) if t > 1 else 1.0
                is_unan = 1.0 if uniq == 1 else 0.0
                has_ver = 1.0 if (t == 3 and p["ver3"] is not None) else 0.0
                g_stats = torch.tensor(
                    [t / 3.0, agree_ratio, is_unan, uniq / float(t), cum_tok / max(c_ref, 1.0), has_ver],
                    dtype=torch.float32,
                )

                ver_sc = float(p["ver3"]["score"]) if (t == 3 and p["ver3"] is not None) else None
                ver_tk = (cum_tok + int(p["ver3"]["total_tokens"])) if (t == 3 and p["ver3"] is not None) else None

                steps.append(
                    StepGraphData(
                        step_t=t,
                        task_emb=t_emb,
                        role_embs=sub_roles,
                        resp_embs=sub_resps,
                        lp_vecs=sub_lps,
                        ortho_node_feats=ortho_feats,
                        sup_edges=sup_e,
                        con_edges=con_e,
                        graph_stats=g_stats,
                        node_scores=[float(n["score"]) for n in sub_nodes],
                        cum_tokens=cum_tok,
                        ver_score=ver_sc,
                        ver_tokens=ver_tk,
                        maj_score=majority_or_conf_score(sub_nodes),
                    )
                )
            return TaskTrajectory(benchmark=b, task_id=tid, c_ref=c_ref, steps=steps)

        train_trajs.extend([make_traj(x["task_id"]) for x in tr_items])
        val_trajs.extend([make_traj(x["task_id"]) for x in va_items])
        test_by_domain[b] = [make_traj(x["task_id"]) for x in te_items]

    return train_trajs, val_trajs, test_by_domain, c_ref_by_domain


class MultiStepExecGraphController(nn.Module):
    """Unified Multi-Step Execution Graph Controller with clean A/B/C ablation switches.

    - use_dagnn (Module A): Signed bidirectional FDAGNNEncoder over support & conflict edges.
    - use_orthocov (Module B): Live Exec-OrthoCov sequential & LOO orthogonal semantic residuals.
    - use_adaln (Module C): Sinusoidal lambda conditioning via LambdaAdaLN across GNN & heads.
    """

    def __init__(
        self,
        d_input: int = 384,
        d_model: int = 96,
        lp_dim: int = 6,
        max_nodes: int = 4,
        num_gnn_layers: int = 2,
        lam_dim: int = 64,
        dropout: float = 0.2,
        use_dagnn: bool = True,
        use_orthocov: bool = True,
        use_adaln: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.lam_dim = lam_dim
        self.use_dagnn = use_dagnn
        self.use_orthocov = use_orthocov
        self.use_adaln = use_adaln

        self.task_proj = nn.Sequential(nn.Linear(d_input, d_model), nn.LayerNorm(d_model))
        self.role_proj = nn.Linear(d_input, d_model)
        self.resp_proj = nn.Linear(d_input, d_model)
        self.lp_proj = nn.Sequential(nn.Linear(lp_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.ortho_proj = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.node_norm = nn.LayerNorm(d_model)

        self.lam_mlp = nn.Sequential(nn.Linear(lam_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        # Module A: Signed Exec-DAGNN (support branch + conflict branch)
        self.gnn_sup = FDAGNNEncoder(d_model=d_model, max_nodes=max_nodes, num_layers=num_gnn_layers)
        self.gnn_con = FDAGNNEncoder(d_model=d_model, max_nodes=max_nodes, num_layers=num_gnn_layers)
        self.signed_fuse = nn.Linear(d_model * 2, d_model)

        # Fallback node MLP when Module A is ablated (same capacity, zero graph message passing)
        self.no_gnn_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Head 1: Node credibility scorer (for resolving conflicts at t >= 2)
        self.cred_adaln = LambdaAdaLN(d_model)
        self.cred_head = nn.Sequential(
            nn.Linear(d_model * 2 + 6 + 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

        # Head 2: Multi-step Action Q-head [Q_STOP, Q_EXPAND, Q_VERIFY]
        self.q_fuse = nn.Linear(d_model * 3 + 6 + 3, d_model)
        self.q_adaln = LambdaAdaLN(d_model)
        self.q_drop = nn.Dropout(dropout)
        self.q_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )

    def forward(self, step: StepGraphData, lam: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (q_values [3], cred_logits [t])."""
        dev, dtype = step.task_emb.device, step.task_emb.dtype
        if self.use_adaln:
            lam_t = torch.tensor(float(lam), device=dev, dtype=dtype)
            c_lam = self.lam_mlp(_sinusoidal_lambda_encoding(lam_t, dim=self.lam_dim))
        else:
            c_lam = torch.zeros(self.d_model, device=dev, dtype=dtype)

        z_0 = self.task_proj(step.task_emb)  # [d]
        ortho_f = step.ortho_node_feats if self.use_orthocov else torch.zeros_like(step.ortho_node_feats)

        x_nodes = self.node_norm(
            self.role_proj(step.role_embs)
            + self.resp_proj(step.resp_embs)
            + self.lp_proj(step.lp_vecs)
            + self.ortho_proj(ortho_f)
        )  # [t, d]

        if self.use_dagnn:
            h_sup, g_sup, f_sup, _ = self.gnn_sup(x_nodes, step.sup_edges, c_lam)
            h_con, g_con, f_con, _ = self.gnn_con(x_nodes, step.con_edges, c_lam)
            h_nodes = F.gelu(self.signed_fuse(torch.cat([h_sup, h_con], dim=-1))) + x_nodes
            g_bar = 0.5 * (g_sup + g_con)
            f_bar = 0.5 * (f_sup + f_con)
        else:
            h_nodes = self.no_gnn_mlp(x_nodes) + x_nodes
            g_bar = h_nodes.mean(dim=0)
            f_bar = h_nodes[-1]

        # Node credibility logits [t]
        t = h_nodes.shape[0]
        h_cred = self.cred_adaln(h_nodes, c_lam)
        z0_rep = z_0.unsqueeze(0).expand(t, -1)
        cred_in = torch.cat([h_cred, z0_rep, step.lp_vecs, ortho_f], dim=-1)
        cred_logits = self.cred_head(cred_in).squeeze(-1)  # [t]

        # Action Q-values [3]
        ortho_summary = torch.stack(
            [ortho_f[-1, 0], ortho_f[:, 1].mean(), ortho_f[-1, 2]], dim=0
        )  # [3]
        q_in = torch.cat([z_0, g_bar, f_bar, step.graph_stats, ortho_summary], dim=-1)
        hq = self.q_drop(F.gelu(self.q_adaln(self.q_fuse(q_in), c_lam)))
        q_vals = self.q_head(hq)  # [3]
        return q_vals, cred_logits


def compute_traj_bellman_targets(traj: TaskTrajectory, lam: float, use_cred_scores: Optional[List[float]] = None) -> Dict[int, Dict[int, float]]:
    """Exact backward DP over t=1,2,3 computing Q*_lam(G_t, a)."""
    v_star: Dict[int, float] = {}
    q_star: Dict[int, Dict[int, float]] = {}
    for t in (3, 2, 1):
        st = traj.steps[t - 1]
        stop_sc = use_cred_scores[t - 1] if use_cred_scores is not None else max(st.node_scores) if t == 1 else st.maj_score
        u_stop = stop_sc - lam * float(st.cum_tokens) / float(traj.c_ref)
        qm: Dict[int, float] = {ACTION_STOP: u_stop}
        if t < 3:
            qm[ACTION_PARALLEL] = v_star[t + 1]
        if t == 3 and st.ver_score is not None and st.ver_tokens is not None:
            qm[ACTION_VERIFY] = st.ver_score - lam * float(st.ver_tokens) / float(traj.c_ref)
        q_star[t] = qm
        v_star[t] = max(qm.values())
    return q_star


@torch.no_grad()
def evaluate_controller(
    model: MultiStepExecGraphController,
    trajs: Sequence[TaskTrajectory],
    lam: float,
) -> Dict[str, float]:
    """Roll out controller step-by-step on unseen tasks (strictly causal, zero leakage)."""
    model.eval()
    scores: List[float] = []
    tokens: List[int] = []
    nodes_used: List[int] = []
    utils: List[float] = []
    cred2_scores: List[float] = []
    cred3_scores: List[float] = []
    maj2_scores: List[float] = []
    maj3_scores: List[float] = []

    for traj in trajs:
        # Also measure standalone credibility selection at t=2 and t=3
        _, cl2 = model(traj.steps[1], lam)
        cred2_scores.append(traj.steps[1].node_scores[int(torch.argmax(cl2).item())])
        maj2_scores.append(traj.steps[1].maj_score)

        _, cl3 = model(traj.steps[2], lam)
        cred3_scores.append(traj.steps[2].node_scores[int(torch.argmax(cl3).item())])
        maj3_scores.append(traj.steps[2].maj_score)

        # Causal step-by-step rollout
        decided = False
        for t in (1, 2, 3):
            st = traj.steps[t - 1]
            q_vals, cred_logits = model(st, lam)
            valid = [ACTION_STOP]
            if t < 3:
                valid.append(ACTION_PARALLEL)
            if t == 3 and st.ver_score is not None and st.ver_tokens is not None:
                valid.append(ACTION_VERIFY)

            best_a = max(valid, key=lambda a: float(q_vals[a].item()))
            if best_a == ACTION_STOP:
                sel_idx = 0 if t == 1 else int(torch.argmax(cred_logits).item())
                sc = st.node_scores[sel_idx]
                tk = st.cum_tokens
                scores.append(sc)
                tokens.append(tk)
                nodes_used.append(t)
                utils.append(sc - lam * float(tk) / float(traj.c_ref))
                decided = True
                break
            elif best_a == ACTION_VERIFY:
                assert st.ver_score is not None and st.ver_tokens is not None
                sc = st.ver_score
                tk = st.ver_tokens
                scores.append(sc)
                tokens.append(tk)
                nodes_used.append(4)
                utils.append(sc - lam * float(tk) / float(traj.c_ref))
                decided = True
                break
        if not decided:
            st = traj.steps[2]
            _, cl = model(st, lam)
            sc = st.node_scores[int(torch.argmax(cl).item())]
            tk = st.cum_tokens
            scores.append(sc)
            tokens.append(tk)
            nodes_used.append(3)
            utils.append(sc - lam * float(tk) / float(traj.c_ref))

    return {
        "score": float(np.mean(scores)),
        "utility": float(np.mean(utils)),
        "avg_nodes": float(np.mean(nodes_used)),
        "total_tokens": int(sum(tokens)),
        "avg_tokens": float(np.mean(tokens)),
        "cred2_score": float(np.mean(cred2_scores)),
        "maj2_score": float(np.mean(maj2_scores)),
        "cred3_score": float(np.mean(cred3_scores)),
        "maj3_score": float(np.mean(maj3_scores)),
    }


def train_controller(
    train_trajs: Sequence[TaskTrajectory],
    val_trajs: Sequence[TaskTrajectory],
    use_dagnn: bool,
    use_orthocov: bool,
    use_adaln: bool,
    seed: int = 42,
    epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> MultiStepExecGraphController:
    """Train jointly across all 5 domains & lambda grid with Bellman Q* + node credibility loss."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = MultiStepExecGraphController(
        d_input=384,
        d_model=96,
        lp_dim=6,
        max_nodes=4,
        num_gnn_layers=2,
        lam_dim=64,
        dropout=0.2,
        use_dagnn=use_dagnn,
        use_orthocov=use_orthocov,
        use_adaln=use_adaln,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Precompute Bellman targets for each (traj, lam)
    bellman_cache: Dict[Tuple[int, float], Dict[int, Dict[int, float]]] = {}
    for idx, tr in enumerate(train_trajs):
        for lam in LAM_TRAIN_GRID:
            bellman_cache[(idx, lam)] = compute_traj_bellman_targets(tr, lam=lam)

    best_state = copy.deepcopy(model.state_dict())
    best_val_metric = -1e9
    indices = list(range(len(train_trajs)))

    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(indices)
        batch_size = 16
        for b0 in range(0, len(indices), batch_size):
            batch_ids = indices[b0 : b0 + batch_size]
            opt.zero_grad()
            loss_q_sum = torch.tensor(0.0)
            loss_c_sum = torch.tensor(0.0)
            q_cnt = 0
            c_cnt = 0

            for idx in batch_ids:
                tr = train_trajs[idx]
                # Sample 2 lambdas per task per epoch for strong cross-lambda conditioning
                lams_sampled = random.sample(LAM_TRAIN_GRID, 2)
                for lam in lams_sampled:
                    q_star = bellman_cache[(idx, lam)]
                    for st in tr.steps:
                        q_pred, cred_logits = model(st, lam)
                        qm = q_star[st.step_t]
                        q_tgt = torch.zeros(3)
                        mask = torch.zeros(3)
                        for a, val in qm.items():
                            q_tgt[a] = float(val)
                            mask[a] = 1.0

                        huber = (F.smooth_l1_loss(q_pred, q_tgt, reduction="none", beta=0.05) * mask).sum() / mask.sum().clamp(min=1.0)
                        mq = q_tgt.masked_fill(mask < 0.5, -1e9)
                        mp = q_pred.masked_fill(mask < 0.5, -1e9)
                        rank = -(F.softmax(mq / 0.05, dim=-1) * F.log_softmax(mp / 0.10, dim=-1)).sum()
                        loss_q_sum = loss_q_sum + huber + 0.25 * rank
                        q_cnt += 1

                        # Node credibility supervision on t >= 2 where nodes differ in score
                        if st.step_t >= 2:
                            sc_t = torch.tensor(st.node_scores, dtype=torch.float32)
                            if sc_t.max().item() - sc_t.min().item() > 1e-4:
                                tgt_p = F.softmax(sc_t * 5.0, dim=-1)
                                loss_c_sum = loss_c_sum - (tgt_p * F.log_softmax(cred_logits, dim=-1)).sum()
                                c_cnt += 1

            loss = loss_q_sum / max(q_cnt, 1) + 0.5 * (loss_c_sum / max(c_cnt, 1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep % 5 == 0 or ep == epochs:
            # Validate average utility across all eval lambdas (tests cross-lambda Pareto skill!)
            val_us = [evaluate_controller(model, val_trajs, lam)["utility"] for lam in LAM_EVAL_GRID]
            mean_val_u = float(np.mean(val_us))
            if mean_val_u > best_val_metric + 1e-6:
                best_val_metric = mean_val_u
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model


def main() -> None:
    t_start = time.time()
    cache_path = REPO_ROOT / "results/exp05_cascade/minilm_embs.pt"
    emb_cache = load_or_build_embeddings(cache_path)
    train_trajs, val_trajs, test_by_domain, _ = build_trajectories(emb_cache)
    print(f"[Data] Train={len(train_trajs)}, Val={len(val_trajs)}, Test={sum(len(v) for v in test_by_domain.values())} (5 domains)")

    # Reference baselines on 996 test tasks
    solo_scores, solo_toks = [], []
    full3_scores, full3_toks = [], []
    for b in BENCHES:
        ts = test_by_domain[b]
        solo_scores.append(float(np.mean([tr.steps[0].node_scores[0] for tr in ts])))
        solo_toks.append(sum(tr.steps[0].cum_tokens for tr in ts))
        full3_scores.append(float(np.mean([tr.steps[2].maj_score for tr in ts])))
        full3_toks.append(sum(tr.steps[2].cum_tokens for tr in ts))
    print(f"[Baselines] Solo-1: MacroScore={np.mean(solo_scores)*100:.2f}%, TotalTok={sum(solo_toks)/1e6:.2f}M")
    print(f"[Baselines] Full3-MajVote: MacroScore={np.mean(full3_scores)*100:.2f}%, TotalTok={sum(full3_toks)/1e6:.2f}M")

    variants = [
        ("Full (A+B+C)", True, True, True),
        ("w/o A (Exec-DAGNN)", False, True, True),
        ("w/o B (Exec-OrthoCov)", True, False, True),
        ("w/o C (LambdaAdaLN)", True, True, False),
    ]
    seeds = [42, 43, 44]
    results: Dict[str, Any] = {"seeds": seeds, "lam_eval_grid": LAM_EVAL_GRID, "variants": {}}

    for vname, u_a, u_b, u_c in variants:
        t_v = time.time()
        print(f"\n=== Training Variant: {vname} (A={u_a}, B={u_b}, C={u_c}) ===")
        per_lam_seed: Dict[str, List[Dict[str, float]]] = {str(l): [] for l in LAM_EVAL_GRID}
        per_domain_lam005: Dict[str, List[Dict[str, float]]] = {b: [] for b in BENCHES}

        for sd in seeds:
            model = train_controller(
                train_trajs, val_trajs, use_dagnn=u_a, use_orthocov=u_b, use_adaln=u_c, seed=sd, epochs=35
            )
            for lam in LAM_EVAL_GRID:
                d_res = {b: evaluate_controller(model, test_by_domain[b], lam) for b in BENCHES}
                macro = {
                    "score": float(np.mean([d_res[b]["score"] for b in BENCHES])),
                    "utility": float(np.mean([d_res[b]["utility"] for b in BENCHES])),
                    "avg_nodes": float(np.mean([d_res[b]["avg_nodes"] for b in BENCHES])),
                    "total_tokens": float(sum(d_res[b]["total_tokens"] for b in BENCHES)),
                    "cred2_score": float(np.mean([d_res[b]["cred2_score"] for b in BENCHES])),
                    "cred3_score": float(np.mean([d_res[b]["cred3_score"] for b in BENCHES])),
                }
                per_lam_seed[str(lam)].append(macro)
                if abs(lam - 0.05) < 1e-6:
                    for b in BENCHES:
                        per_domain_lam005[b].append(d_res[b])

        # Aggregate across 3 seeds
        summary_by_lam: Dict[str, Any] = {}
        all_lam_u = []
        for lam in LAM_EVAL_GRID:
            rows = per_lam_seed[str(lam)]
            mean_u = float(np.mean([r["utility"] for r in rows]))
            all_lam_u.append(mean_u)
            summary_by_lam[str(lam)] = {
                "score_mean": float(np.mean([r["score"] for r in rows])),
                "score_std": float(np.std([r["score"] for r in rows])),
                "utility_mean": mean_u,
                "utility_std": float(np.std([r["utility"] for r in rows])),
                "avg_nodes_mean": float(np.mean([r["avg_nodes"] for r in rows])),
                "total_tokens_M": float(np.mean([r["total_tokens"] for r in rows])) / 1e6,
                "cred2_mean": float(np.mean([r["cred2_score"] for r in rows])),
                "cred3_mean": float(np.mean([r["cred3_score"] for r in rows])),
            }

        per_dom_summary = {
            b: {
                "score_mean": float(np.mean([r["score"] for r in per_domain_lam005[b]])),
                "utility_mean": float(np.mean([r["utility"] for r in per_domain_lam005[b]])),
                "avg_nodes_mean": float(np.mean([r["avg_nodes"] for r in per_domain_lam005[b]])),
                "cred3_mean": float(np.mean([r["cred3_score"] for r in per_domain_lam005[b]])),
                "maj3_mean": float(np.mean([r["maj3_score"] for r in per_domain_lam005[b]])),
            }
            for b in BENCHES
        }

        results["variants"][vname] = {
            "pareto_mean_utility": float(np.mean(all_lam_u)),
            "by_lam": summary_by_lam,
            "per_domain_lam005": per_dom_summary,
        }
        s005 = summary_by_lam["0.05"]
        s000 = summary_by_lam["0.0"]
        print(
            f"  Done ({time.time()-t_v:.1f}s) | lam=0.0: Score={s000['score_mean']*100:.2f}%±{s000['score_std']*100:.2f}% "
            f"(N={s000['avg_nodes_mean']:.2f}, {s000['total_tokens_M']:.2f}M) | "
            f"lam=0.05: Score={s005['score_mean']*100:.2f}%, U={s005['utility_mean']:.4f} (N={s005['avg_nodes_mean']:.2f}, {s005['total_tokens_M']:.2f}M) | "
            f"ParetoAvgU={np.mean(all_lam_u):.4f} | Cred3={s005['cred3_mean']*100:.2f}%"
        )

    out_path = REPO_ROOT / "results/exp05_cascade/exp06_multistep_ablation.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Done] Total elapsed: {time.time() - t_start:.1f}s -> saved to {out_path}")


if __name__ == "__main__":
    main()
