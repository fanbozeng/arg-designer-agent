"""EXP-02 Stage B: Controlled 6-Method Training & Held-Out Evaluation.

Trains all 6 controlled groups on the exact same Stage A cached prefix trees (zero extra collection API):
  1. Solo-Matched        : Fixed Knowlegable Expert solo (T=0.2, Solo Bypass)
  2. B_Router            : Cost-sensitive binary router between Solo-Fixed and val-best fixed multi-agent graph
  3. O_WholeGraph_1DGRU  : 1D-GRU + role-count encoder + Warm-Start MLE -> Whole-Graph Listwise + traj KL
  4. O_WholeGraph_FDAGNN : F-DAGNN + OrthoCov encoder  + Warm-Start MLE -> Whole-Graph Listwise + traj KL
  5. P_1DGRU             : 1D-GRU + role-count encoder + Warm-Start MLE -> Prefix Bellman-Listwise + step KL
  6. Prefix-MU-ARG       : F-DAGNN + OrthoCov encoder  + Warm-Start MLE -> Prefix Bellman-Listwise + step KL

Evaluates all 6 methods on the exact 160 Held-Out test tasks per domain (HotpotQA & MMLU-Pro)
using the unified canonical frontier-leaf executor (temperature=0.2) with crash-safe canonical
test execution caching, computes fixed-denominator metrics, exact graph structural probes,
task-cluster bootstrap 95% CIs, and outputs the unambiguous Stage B gate verdict.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiment.run_pilot_stage_a import (
    GDESIGNER_ROOT,
    MMLU_ROLES,
    AsyncLLMRunner,
    build_tree_for_task,
    ck_to_str,
    execute_canonical_graph,
    format_task,
)
from prefix_mu_arg.canonical import (
    CanonicalGraphKey,
    Trajectory,
    TrajectoryKey,
    dag_topological_coords,
    mask_int_to_list,
    mask_list_to_int,
    trajectory_to_edges,
)
from prefix_mu_arg.collector import build_mandatory_router_menu
from prefix_mu_arg.data_utils import group_split_by_task_id
from prefix_mu_arg.model import (
    EncodedContext,
    FrozenMiniLMTokenEncoder,
    LambdaAdaLN,
    PrefixMUARGModel,
    _append_mask_edges,
    _sinusoidal_lambda_encoding,
)
from prefix_mu_arg.prefix_tree import (
    STOP_ACTION,
    PrefixTree,
    bellman_backup,
    prefix_listwise_loss,
    warm_start_mle_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Controlled Architecture Ablation: 1D-GRU + Role-Count (Parameter-Matched)
# ---------------------------------------------------------------------------
class OneDGRUModel(nn.Module):
    """Controlled 1D-GRU + role-count ablation sharing the exact same interface as PrefixMUARGModel."""

    def __init__(
        self,
        num_roles: int,
        d_input: int = 384,
        d_model: int = 256,
        max_nodes: int = 5,
        lam_dim: int = 64,
    ):
        super().__init__()
        self.num_roles = num_roles
        self.d_input = d_input
        self.d_model = d_model
        self.max_nodes = max_nodes
        self.lam_dim = lam_dim
        self.scale = 1.0 / math.sqrt(d_model)

        self.tok_proj = nn.Sequential(nn.Linear(d_input, d_model), nn.LayerNorm(d_model))
        self.role_proj = nn.Sequential(
            nn.Linear(d_input, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.e_stop = nn.Parameter(torch.randn(d_model) * 0.02)
        self.b_stop = nn.Parameter(torch.zeros(1))

        self.lam_mlp = nn.Sequential(
            nn.Linear(lam_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.w_stop_lam = nn.Linear(d_model, 1, bias=False)

        # 1D-GRU over role sequence (ignores graph edges) + scalar role-count projection
        self.gru = nn.GRU(input_size=d_model, hidden_size=d_model, num_layers=1, batch_first=True)
        self.count_proj = nn.Sequential(nn.Linear(num_roles, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.dec_proj = nn.Linear(d_model * 3, d_model)
        self.dec_adaln = LambdaAdaLN(d_model)

        # Same joint 2^t edge-mask categorical head
        self.card_emb = nn.Embedding(max_nodes + 1, d_model)
        self.mask_src = nn.Linear(d_model, d_model)
        self.mask_dst = nn.Linear(d_model, d_model)
        self.mask_ctx = nn.Linear(d_model, d_model)
        self.mask_adaln = LambdaAdaLN(d_model)
        self.mask_out = nn.Linear(d_model, 1)

    def encode_task(self, h_tok: torch.Tensor, m_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_tok = self.tok_proj(h_tok)
        w = m_x.float().unsqueeze(-1)
        z_0 = (z_tok * w).sum(dim=0) / w.sum().clamp(min=1.0)
        return z_tok, z_0

    def encode_roles(self, raw_role_embs: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.role_proj(raw_role_embs), p=2, dim=-1, eps=1e-8)

    def encode_lambda(self, lam: float | torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        lam_t = lam if isinstance(lam, torch.Tensor) else torch.tensor(float(lam), device=device, dtype=dtype)
        return self.lam_mlp(_sinusoidal_lambda_encoding(lam_t, dim=self.lam_dim))

    def encode_context(
        self,
        h_tok: torch.Tensor,
        m_x: torch.Tensor,
        raw_role_embs: torch.Tensor,
        lam: float | torch.Tensor,
    ) -> EncodedContext:
        z_tok, z_0 = self.encode_task(h_tok, m_x)
        all_role_embs = self.encode_roles(raw_role_embs)
        c_lam = self.encode_lambda(lam, z_tok.device, z_tok.dtype)
        return EncodedContext(z_tok=z_tok, m_x=m_x, z_0=z_0, all_role_embs=all_role_embs, c_lam=c_lam)

    def step_distributions(
        self,
        ctx: EncodedContext,
        prefix_roles: Sequence[int],
        prefix_edges: Sequence[Tuple[int, int]],
        disable_reverse_msg: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        del prefix_edges, disable_reverse_msg  # 1D-GRU ignores topology edges
        t = len(prefix_roles)
        R = ctx.all_role_embs.shape[0]
        dev, dtype = ctx.all_role_embs.device, ctx.all_role_embs.dtype

        if t >= self.max_nodes:
            node_probs = torch.zeros(R + 1, device=dev, dtype=dtype)
            node_probs[R] = 1.0
            return node_probs, None

        counts = torch.zeros(self.num_roles, device=dev, dtype=dtype)
        for r in prefix_roles:
            counts[r] += 1.0
        cnt_feat = self.count_proj(counts)

        if t == 0:
            h_nodes = torch.empty((0, self.d_model), device=dev, dtype=dtype)
            h_last = torch.zeros(self.d_model, device=dev, dtype=dtype)
        else:
            idx = torch.tensor(prefix_roles, device=dev, dtype=torch.long)
            seq = ctx.all_role_embs[idx].unsqueeze(0)  # [1, t, d]
            out, h_n = self.gru(seq)
            h_nodes = out.squeeze(0)  # [t, d]
            h_last = h_n.squeeze(0).squeeze(0)  # [d]

        u_dec = self.dec_adaln(self.dec_proj(torch.cat([ctx.z_0, h_last, cnt_feat], dim=-1)), ctx.c_lam)
        role_logits = (ctx.all_role_embs @ u_dec) * self.scale

        if t == 0:
            return F.softmax(role_logits, dim=-1), None

        stop_logit = torch.dot(u_dec, self.e_stop) * self.scale + self.w_stop_lam(ctx.c_lam).squeeze(-1) + self.b_stop.squeeze(-1)
        node_probs = F.softmax(torch.cat([role_logits, stop_logit.unsqueeze(0)], dim=0), dim=-1)

        num_masks = 1 << t
        mask_mat = torch.tensor([mask_int_to_list(m_int, t) for m_int in range(num_masks)], device=dev, dtype=dtype)
        h_mask = mask_mat @ h_nodes
        card_idx = mask_mat.sum(dim=-1).long()
        src_feat = self.mask_src(h_mask) + self.card_emb(card_idx)
        dst_feat = self.mask_dst(ctx.all_role_embs)
        ctx_feat = self.mask_ctx(u_dec)
        combined = src_feat.unsqueeze(0) + dst_feat.unsqueeze(1) + ctx_feat.view(1, 1, -1)
        mask_logits = self.mask_out(F.gelu(self.mask_adaln(combined, ctx.c_lam))).squeeze(-1)
        mask_probs = F.softmax(mask_logits, dim=-1)
        return node_probs, mask_probs

    def trajectory_log_prob(
        self,
        h_tok: torch.Tensor,
        m_x: torch.Tensor,
        raw_role_embs: torch.Tensor,
        traj: Trajectory,
        lam: float,
    ) -> torch.Tensor:
        ctx = self.encode_context(h_tok, m_x, raw_role_embs, lam)
        R = ctx.all_role_embs.shape[0]
        eps = 1e-12
        log_p = torch.tensor(0.0, device=ctx.z_tok.device, dtype=ctx.z_tok.dtype)
        prefix_roles: List[int] = []
        prefix_edges: List[Tuple[int, int]] = []
        for t, (r_t, m_t) in enumerate(traj.steps):
            node_probs, mask_probs = self.step_distributions(ctx, prefix_roles, prefix_edges)
            log_p = log_p + torch.log(node_probs[r_t].clamp(min=eps))
            if t >= 1:
                assert mask_probs is not None
                log_p = log_p + torch.log(mask_probs[r_t, m_t].clamp(min=eps))
                _append_mask_edges(prefix_edges, t, m_t)
            prefix_roles.append(r_t)
        if traj.num_nodes < self.max_nodes:
            node_probs, _ = self.step_distributions(ctx, prefix_roles, prefix_edges)
            log_p = log_p + torch.log(node_probs[R].clamp(min=eps))
        return log_p

    @torch.no_grad()
    def greedy_decode(
        self,
        h_tok: torch.Tensor,
        m_x: torch.Tensor,
        raw_role_embs: torch.Tensor,
        lam: float,
    ) -> Trajectory:
        self.eval()
        ctx = self.encode_context(h_tok, m_x, raw_role_embs, lam)
        R = ctx.all_role_embs.shape[0]
        steps: List[Tuple[int, int]] = []
        prefix_roles: List[int] = []
        prefix_edges: List[Tuple[int, int]] = []

        for t in range(self.max_nodes):
            node_probs, mask_probs = self.step_distributions(ctx, prefix_roles, prefix_edges)
            if t == 0:
                best_r = int(torch.argmax(node_probs).item())
                steps.append((best_r, 0))
                prefix_roles.append(best_r)
                continue

            assert mask_probs is not None and mask_probs.shape[1] == (1 << t)
            stop_p = float(node_probs[R].item())
            joint_p = node_probs[:R].unsqueeze(-1) * mask_probs
            flat_idx = int(torch.argmax(joint_p).item())
            best_r = flat_idx // (1 << t)
            best_m = flat_idx % (1 << t)
            best_ext_p = float(joint_p[best_r, best_m].item())
            if stop_p >= best_ext_p:
                break
            steps.append((best_r, best_m))
            _append_mask_edges(prefix_edges, t, best_m)
            prefix_roles.append(best_r)
        return Trajectory(tuple(steps))


# ---------------------------------------------------------------------------
# Controlled Objective Ablation: Whole-Graph Listwise over all stoppable prefixes
# ---------------------------------------------------------------------------
def whole_graph_listwise_loss(
    model: nn.Module,
    ref_model: nn.Module,
    h_tok: torch.Tensor,
    m_x: torch.Tensor,
    raw_role_embs: torch.Tensor,
    tree: PrefixTree,
    lam: float,
    tau_temp: float = 0.1,
    beta_kl: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Whole-graph Plackett-Luce Listwise CE over all stoppable prefixes in T_i + trajectory KL."""
    stoppable = [n for n in tree.nodes.values() if len(n.trajectory_key) >= 1]
    if not stoppable:
        zero = torch.tensor(0.0, device=h_tok.device, dtype=h_tok.dtype, requires_grad=True)
        return zero, {"ce": 0.0, "kl": 0.0}

    ctx = model.encode_context(h_tok, m_x, raw_role_embs, lam)
    with torch.no_grad():
        ref_ctx = ref_model.encode_context(h_tok, m_x, raw_role_embs, lam)
    R = ctx.all_role_embs.shape[0]
    eps = 1e-12

    # Cache step_distributions by prefix_key to avoid recomputation
    step_cache: Dict[TrajectoryKey, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
    ref_cache: Dict[TrajectoryKey, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}

    def get_step(key: TrajectoryKey) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if key not in step_cache:
            roles = [r for r, _ in key]
            edges = trajectory_to_edges(key)
            step_cache[key] = model.step_distributions(ctx, roles, edges)
        return step_cache[key]

    def get_ref_step(key: TrajectoryKey) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if key not in ref_cache:
            roles = [r for r, _ in key]
            edges = trajectory_to_edges(key)
            with torch.no_grad():
                ref_cache[key] = ref_model.step_distributions(ref_ctx, roles, edges)
        return ref_cache[key]

    log_ps: List[torch.Tensor] = []
    ref_log_ps: List[torch.Tensor] = []
    utilities: List[float] = []

    for node in stoppable:
        assert node.score is not None and node.cost is not None
        utilities.append(node.score - lam * node.cost)
        tk = node.trajectory_key
        lp = torch.tensor(0.0, device=ctx.z_tok.device, dtype=ctx.z_tok.dtype)
        rlp = torch.tensor(0.0, device=ctx.z_tok.device, dtype=ctx.z_tok.dtype)
        for t, (r_t, m_t) in enumerate(tk):
            pk = tk[:t]
            np_t, mp_t = get_step(pk)
            rnp_t, rmp_t = get_ref_step(pk)
            lp = lp + torch.log(np_t[r_t].clamp(min=eps))
            rlp = rlp + torch.log(rnp_t[r_t].clamp(min=eps))
            if t >= 1:
                assert mp_t is not None and rmp_t is not None
                lp = lp + torch.log(mp_t[r_t, m_t].clamp(min=eps))
                rlp = rlp + torch.log(rmp_t[r_t, m_t].clamp(min=eps))
        if len(tk) < model.max_nodes:
            np_end, _ = get_step(tk)
            rnp_end, _ = get_ref_step(tk)
            lp = lp + torch.log(np_end[R].clamp(min=eps))
            rlp = rlp + torch.log(rnp_end[R].clamp(min=eps))
        log_ps.append(lp)
        ref_log_ps.append(rlp)

    u_t = torch.tensor(utilities, device=ctx.z_tok.device, dtype=ctx.z_tok.dtype)
    weights = F.softmax(u_t / tau_temp, dim=0)
    lp_vec = torch.stack(log_ps)
    rlp_vec = torch.stack(ref_log_ps)
    log_q = F.log_softmax(lp_vec, dim=0)
    log_q_ref = F.log_softmax(rlp_vec, dim=0)
    ce = -(weights * log_q).sum()
    q = torch.exp(log_q)
    kl = (q * (log_q - log_q_ref)).sum().clamp(min=0.0)
    loss = ce + beta_kl * kl
    return loss, {"ce": float(ce.item()), "kl": float(kl.item())}


# ---------------------------------------------------------------------------
# B_Router: Cost-Sensitive Binary Router (Solo-Fixed vs Val-Best Fixed Multi)
# ---------------------------------------------------------------------------
class BinaryRouter(nn.Module):
    def __init__(self, d_input: int = 384, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_input, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

    def forward(self, z_mean: torch.Tensor) -> torch.Tensor:
        return self.net(z_mean).squeeze(-1)


def train_b_router(
    train_items: List[Dict[str, Any]],
    val_items: List[Dict[str, Any]],
    mandatory: Dict[str, Trajectory],
    c_ref: float,
    lam: float,
    seed: int = 42,
) -> Tuple[BinaryRouter, str, float, Dict[str, float]]:
    """Select best fixed multi-agent graph on val8, train utility-weighted binary router on train32, tune threshold on val8."""
    set_seed(seed)
    solo_ck = ck_to_str(mandatory["Solo-Fixed"].canonical_graph_key())

    # 1. Pick best fixed multi-agent candidate on val8
    best_multi_name = "Chain-3"
    best_multi_val_u = -1e9
    for cand in ["Chain-3", "RefMulti-4"]:
        ck = ck_to_str(mandatory[cand].canonical_graph_key())
        us = [it["exec_map"][ck]["score"] - lam * it["exec_map"][ck]["total_tokens"] / c_ref for it in val_items]
        mean_u = float(np.mean(us))
        if mean_u > best_multi_val_u:
            best_multi_val_u = mean_u
            best_multi_name = cand
    multi_ck = ck_to_str(mandatory[best_multi_name].canonical_graph_key())

    # 2. Prepare train features & utility-weighted labels
    x_tr = torch.stack([it["task_mean_emb"] for it in train_items])
    u_solo_tr = np.array([it["exec_map"][solo_ck]["score"] - lam * it["exec_map"][solo_ck]["total_tokens"] / c_ref for it in train_items])
    u_multi_tr = np.array([it["exec_map"][multi_ck]["score"] - lam * it["exec_map"][multi_ck]["total_tokens"] / c_ref for it in train_items])
    diff_tr = u_multi_tr - u_solo_tr
    y_tr = torch.tensor((diff_tr > 0.0).astype(np.float32))
    w_tr = torch.tensor(np.maximum(np.abs(diff_tr), 0.01).astype(np.float32))

    x_va = torch.stack([it["task_mean_emb"] for it in val_items])
    u_solo_va = np.array([it["exec_map"][solo_ck]["score"] - lam * it["exec_map"][solo_ck]["total_tokens"] / c_ref for it in val_items])
    u_multi_va = np.array([it["exec_map"][multi_ck]["score"] - lam * it["exec_map"][multi_ck]["total_tokens"] / c_ref for it in val_items])

    router = BinaryRouter(d_input=x_tr.shape[-1], hidden=128)
    opt = torch.optim.AdamW(router.parameters(), lr=2e-3, weight_decay=1e-2)

    best_state = copy.deepcopy(router.state_dict())
    best_thresh = 0.5
    best_val_u = float(np.mean(u_solo_va))

    for _ in range(80):
        router.train()
        opt.zero_grad()
        logits = router(x_tr)
        loss = (F.binary_cross_entropy_with_logits(logits, y_tr, reduction="none") * w_tr).mean()
        loss.backward()
        opt.step()

        router.eval()
        with torch.no_grad():
            probs = torch.sigmoid(router(x_va)).numpy()
        for th in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]:
            choose_multi = probs >= th
            u_sel = np.where(choose_multi, u_multi_va, u_solo_va)
            mean_u = float(np.mean(u_sel))
            if mean_u > best_val_u + 1e-9:
                best_val_u = mean_u
                best_thresh = th
                best_state = copy.deepcopy(router.state_dict())

    router.load_state_dict(best_state)
    router.eval()
    return router, best_multi_name, best_thresh, {
        "selected_fixed_multi": best_multi_name,
        "val_solo_u": float(np.mean(u_solo_va)),
        "val_multi_u": float(np.mean(u_multi_va)),
        "val_router_u": best_val_u,
        "threshold": best_thresh,
        "train_pos_rate": float(y_tr.mean().item()),
    }


# ---------------------------------------------------------------------------
# Offline Zero-API Validation Scoring & Training Loop for Autoregressive Models
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_model_offline_val(
    model: nn.Module,
    val_items: List[Dict[str, Any]],
    raw_role_embs: torch.Tensor,
    lam: float,
) -> float:
    """Zero-API expected utility on cached val8 trees: E_{tau ~ pi_theta(.|T_i)}[U_lam(tau)]."""
    model.eval()
    vals: List[float] = []
    for it in val_items:
        tree: PrefixTree = it["tree"]
        stoppable = [n for n in tree.nodes.values() if len(n.trajectory_key) >= 1]
        lps = []
        us = []
        for n in stoppable:
            assert n.score is not None and n.cost is not None
            lp = model.trajectory_log_prob(it["h_tok"], it["m_x"], raw_role_embs, Trajectory(n.trajectory_key), lam)
            lps.append(lp)
            us.append(n.score - lam * n.cost)
        probs = F.softmax(torch.stack(lps), dim=0)
        u_t = torch.tensor(us, dtype=probs.dtype)
        vals.append(float((probs * u_t).sum().item()))
    return float(np.mean(vals))


def train_ar_model(
    method_name: str,
    model: nn.Module,
    train_items: List[Dict[str, Any]],
    val_items: List[Dict[str, Any]],
    raw_role_embs: torch.Tensor,
    lam_eval: float = 0.05,
    lam_grid: Sequence[float] = (0.0, 0.05, 0.15),
    mle_epochs: int = 15,
    listwise_epochs: int = 25,
    tau_temp: float = 0.1,
    beta_kl: float = 0.05,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Stage 1: Warm-Start MLE -> Stage 2: Prefix Bellman-Listwise or Whole-Graph Listwise."""
    set_seed(seed)
    is_prefix = method_name in ("P_1DGRU", "Prefix-MU-ARG")

    # Stage 1: Warm-Start MLE on best_terminal_traj[()] for each (task, lam)
    opt1 = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    mle_losses: List[float] = []
    for ep in range(mle_epochs):
        model.train()
        order = list(range(len(train_items)))
        random.shuffle(order)
        ep_loss = 0.0
        steps = 0
        for idx in order:
            it = train_items[idx]
            lam = lam_grid[(ep + idx) % len(lam_grid)]
            b_res = bellman_backup(it["tree"], lam)
            # Best action from empty root ()
            q0 = b_res.q_star[()]
            best_a0 = max(q0.keys(), key=lambda a: q0[a])
            best_tk = b_res.best_terminal_traj[()][best_a0]
            opt1.zero_grad()
            loss = warm_start_mle_loss(model, it["h_tok"], it["m_x"], raw_role_embs, Trajectory(best_tk), lam)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
            ep_loss += float(loss.item())
            steps += 1
        mle_losses.append(ep_loss / max(steps, 1))

    # Freeze reference policy pi_ref after Warm-Start
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    best_val_eu = evaluate_model_offline_val(model, val_items, raw_role_embs, lam_eval)
    best_state = copy.deepcopy(model.state_dict())
    best_ep = 0

    # Stage 2: Listwise Fine-Tuning
    opt2 = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    lw_losses: List[float] = []
    for ep in range(1, listwise_epochs + 1):
        model.train()
        order = list(range(len(train_items)))
        random.shuffle(order)
        ep_loss = 0.0
        steps = 0
        for idx in order:
            it = train_items[idx]
            lam = lam_grid[(ep + idx) % len(lam_grid)]
            opt2.zero_grad()
            if is_prefix:
                loss, _ = prefix_listwise_loss(
                    model, ref_model, it["h_tok"], it["m_x"], raw_role_embs, it["tree"], lam, tau_temp=tau_temp, beta_kl=beta_kl
                )
            else:
                loss, _ = whole_graph_listwise_loss(
                    model, ref_model, it["h_tok"], it["m_x"], raw_role_embs, it["tree"], lam, tau_temp=tau_temp, beta_kl=beta_kl
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            ep_loss += float(loss.item())
            steps += 1
        lw_losses.append(ep_loss / max(steps, 1))

        val_eu = evaluate_model_offline_val(model, val_items, raw_role_embs, lam_eval)
        if val_eu > best_val_eu + 1e-6:
            best_val_eu = val_eu
            best_state = copy.deepcopy(model.state_dict())
            best_ep = ep

    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "mle_loss_start": round(mle_losses[0], 4),
        "mle_loss_end": round(mle_losses[-1], 4),
        "lw_loss_start": round(lw_losses[0], 4),
        "lw_loss_end": round(lw_losses[-1], 4),
        "best_val_expected_u": round(best_val_eu, 5),
        "best_epoch": best_ep,
    }


# ---------------------------------------------------------------------------
# Structural Probes & Task-Cluster Bootstrap
# ---------------------------------------------------------------------------
def compute_graph_probes(traj: Trajectory, role_embs_unit: torch.Tensor) -> Dict[str, float]:
    n = traj.num_nodes
    edges = trajectory_to_edges(traj.steps)
    in_deg = [0] * n
    out_deg = [0] * n
    adj_u: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        out_deg[u] += 1
        in_deg[v] += 1
        adj_u[u].append(v)
        adj_u[v].append(u)

    # Weakly connected components
    seen = [False] * n
    wcc = 0
    for i in range(n):
        if not seen[i]:
            wcc += 1
            q = deque([i])
            seen[i] = True
            while q:
                cur = q.popleft()
                for nb in adj_u[cur]:
                    if not seen[nb]:
                        seen[nb] = True
                        q.append(nb)

    beta1 = len(edges) - n + wcc
    mpr = 1.0 if any(d >= 2 for d in in_deg) else 0.0
    ucr = 1.0 if beta1 >= 1 else 0.0
    leaves = sum(1 for d in out_deg if d == 0)
    fcr = float(leaves) / float(max(n, 1))

    # Vol_sem = log det(I + E_V E_V^T)
    r_idx = torch.tensor([r for r, _ in traj.steps], dtype=torch.long)
    ev = role_embs_unit[r_idx]  # [n, d]
    gram = torch.eye(n, dtype=torch.float64) + (ev.double() @ ev.double().T)
    vol_sem = float(torch.linalg.slogdet(gram)[1].item())

    return {
        "num_nodes": float(n),
        "is_solo": 1.0 if n == 1 else 0.0,
        "mpr": mpr,
        "ucr": ucr,
        "wcc": float(wcc),
        "fcr": fcr,
        "vol_sem": vol_sem,
    }


def build_candidate_ck_set(
    task_mean_emb: torch.Tensor,
    role_embs_unit: torch.Tensor,
    branch_schedule: Sequence[int],
) -> set[str]:
    """Compute exact canonical-key set that the deterministic collector would have visited for a task."""
    R = role_embs_unit.shape[0]
    sims = F.cosine_similarity(task_mean_emb.unsqueeze(0), role_embs_unit, dim=-1).tolist()
    ranked_roles = sorted(range(R), key=lambda r: (-sims[r], r))
    k0 = min(branch_schedule[0], R)
    frontier: List[TrajectoryKey] = [((r, 0),) for r in ranked_roles[:k0]]
    all_tks: List[TrajectoryKey] = list(frontier)
    for t in range(1, len(branch_schedule)):
        k_t = branch_schedule[t]
        nxt: List[TrajectoryKey] = []
        for pk in frontier:
            used = {r for r, _ in pk}
            unused = [r for r in ranked_roles if r not in used]
            pool = unused if len(unused) >= k_t else (unused + [r for r in ranked_roles if r in used])
            _, _, _, fflags = dag_topological_coords(t, trajectory_to_edges(pk))
            fmask = mask_list_to_int(fflags)
            cands = [(pool[0], fmask)]
            if k_t >= 2 and len(pool) >= 2:
                am = 0 if t == 1 else (1 << (t - 1))
                if (pool[1], am) not in cands:
                    cands.append((pool[1], am))
            for act in cands:
                ck_t = pk + (act,)
                nxt.append(ck_t)
                all_tks.append(ck_t)
        frontier = nxt
    return {ck_to_str(Trajectory(tk).canonical_graph_key()) for tk in all_tks}


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
    }


# ---------------------------------------------------------------------------
# Main Stage B Runner per Domain
# ---------------------------------------------------------------------------
async def run_domain_stage_b(
    benchmark: str,
    out_dir: Path,
    llm_name: str,
    lam_eval: float,
    concurrency: int,
    seed: int,
    train_only: bool,
    reuse_ckpt: bool = False,
) -> Dict[str, Any]:
    dom_dir = out_dir / benchmark
    ckpt_dir = dom_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    reexec = json.loads((dom_dir / "reexec_retention_check.json").read_text(encoding="utf-8"))
    c_ref = float(reexec["c_ref_train32"])
    branch_schedule = tuple(int(x) for x in reexec["branch_schedule"])

    role_names = sorted(MMLU_ROLES.keys())
    role_to_id = {r: i for i, r in enumerate(role_names)}
    id_to_role = {i: r for i, r in enumerate(role_names)}
    mandatory = build_mandatory_router_menu(role_to_id)

    encoder = FrozenMiniLMTokenEncoder()
    raw_role_embs = encoder.encode_role_descriptions([f"{r}: {MMLU_ROLES[r].strip()}" for r in role_names]).cpu()
    role_embs_unit = F.normalize(raw_role_embs, p=2, dim=-1)

    data_path = (
        GDESIGNER_ROOT / "datasets/new_benchmarks/hotpotqa_200.jsonl"
        if benchmark == "hotpotqa"
        else GDESIGNER_ROOT / "datasets/mmlu_pro/mmlu_pro_200.jsonl"
    )
    all_records = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    trainval_raw = all_records[:40]
    test_raw = all_records[40:200]
    assert len(test_raw) == 160, f"Expected 160 held-out test tasks, got {len(test_raw)}"

    # Load Stage A cached trees
    cache_rows = [json.loads(l) for l in (dom_dir / "prefix_trees_trainval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cache_by_tid = {r["task_id"]: r for r in cache_rows}

    tv_items_raw = [{"task_id": r.get("id", r.get("question_id", f"{benchmark}_{i}")), "rec": r} for i, r in enumerate(trainval_raw)]
    tr_raw, va_raw = group_split_by_task_id(tv_items_raw, val_ratio=0.2, seed=42)

    def prepare_tv_items(split_raw: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for x in split_raw:
            tid = x["task_id"]
            rec = x["rec"]
            text = format_task(benchmark, rec)
            embed_text = rec["question"] if benchmark == "hotpotqa" else f"{rec['question']} " + " ".join(rec.get("options", []))
            h_tok, m_x = encoder.encode_task_tokens(embed_text)
            h_tok, m_x = h_tok.cpu(), m_x.cpu()
            mean_emb = (h_tok * m_x.float().unsqueeze(-1)).sum(dim=0) / m_x.float().sum().clamp(min=1.0)
            exec_map = cache_by_tid[tid]["exec_map"]
            tree = build_tree_for_task(tid, mean_emb, raw_role_embs, branch_schedule, exec_map, c_ref)
            out.append({
                "task_id": tid,
                "rec": x["rec"],
                "task_text": text,
                "h_tok": h_tok,
                "m_x": m_x,
                "task_mean_emb": mean_emb,
                "exec_map": exec_map,
                "tree": tree,
            })
        return out

    print(f"\n[{benchmark}] Encoding 40 train/val tasks & reconstructing Stage A prefix trees...", flush=True)
    train_items = prepare_tv_items(tr_raw)
    val_items = prepare_tv_items(va_raw)

    # Train or load all 5 learned methods (0 API calls!)
    t_train0 = time.time()
    train_logs: Dict[str, Any] = {}

    router_ckpt = ckpt_dir / f"b_router_seed{seed}.pth"
    if reuse_ckpt and router_ckpt.exists():
        ckpt = torch.load(router_ckpt, map_location="cpu", weights_only=False)
        router = BinaryRouter(d_input=384, hidden=128)
        router.load_state_dict(ckpt["state_dict"])
        router.eval()
        router_log = ckpt["meta"]
        fixed_multi_name = router_log["selected_fixed_multi"]
        router_thresh = float(router_log["threshold"])
        train_logs["B_Router"] = router_log
        print(f"[{benchmark}] B_Router loaded from ckpt | fixed_multi={fixed_multi_name} thresh={router_thresh}", flush=True)
    else:
        router, fixed_multi_name, router_thresh, router_log = train_b_router(
            train_items, val_items, mandatory, c_ref=c_ref, lam=lam_eval, seed=seed
        )
        torch.save({"state_dict": router.state_dict(), "meta": router_log}, router_ckpt)
        train_logs["B_Router"] = router_log
        print(f"[{benchmark}] B_Router trained | fixed_multi={fixed_multi_name} thresh={router_thresh} val_u={router_log['val_router_u']:.4f}", flush=True)

    ar_models: Dict[str, nn.Module] = {}
    specs = [
        ("O_WholeGraph_1DGRU", lambda: OneDGRUModel(num_roles=len(role_names), d_input=384, d_model=256, max_nodes=5)),
        ("O_WholeGraph_FDAGNN", lambda: PrefixMUARGModel(d_input=384, d_model=256, max_nodes=5)),
        ("P_1DGRU", lambda: OneDGRUModel(num_roles=len(role_names), d_input=384, d_model=256, max_nodes=5)),
        ("Prefix-MU-ARG", lambda: PrefixMUARGModel(d_input=384, d_model=256, max_nodes=5)),
    ]
    for m_name, ctor in specs:
        ckpt_path = ckpt_dir / f"{m_name.lower()}_seed{seed}.pth"
        if reuse_ckpt and ckpt_path.exists():
            mdl = ctor()
            mdl.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
            mdl.eval()
            ar_models[m_name] = mdl
            train_logs[m_name] = {"reused_ckpt": str(ckpt_path)}
            print(f"[{benchmark}] {m_name:20s} loaded from ckpt", flush=True)
        else:
            t0 = time.time()
            mdl = ctor()
            mdl, log = train_ar_model(
                m_name, mdl, train_items, val_items, raw_role_embs, lam_eval=lam_eval, seed=seed
            )
            ar_models[m_name] = mdl
            train_logs[m_name] = log
            torch.save(mdl.state_dict(), ckpt_path)
            print(
                f"[{benchmark}] {m_name:20s} trained in {time.time()-t0:.1f}s | "
                f"MLE {log['mle_loss_start']}->{log['mle_loss_end']} | LW {log['lw_loss_start']}->{log['lw_loss_end']} | "
                f"val_EU={log['best_val_expected_u']} (ep {log['best_epoch']})",
                flush=True,
            )

    print(f"[{benchmark}] All 5 models trained in {time.time()-t_train0:.1f}s (0 API calls).", flush=True)

    # Encode 160 Held-Out test tasks & decode trajectories for all 6 methods
    print(f"[{benchmark}] Decoding 160 Held-Out test tasks across all 6 methods...", flush=True)
    test_items: List[Dict[str, Any]] = []
    method_names = ["Solo-Matched", "B_Router", "O_WholeGraph_1DGRU", "O_WholeGraph_FDAGNN", "P_1DGRU", "Prefix-MU-ARG"]
    decoded: Dict[str, List[Trajectory]] = {m: [] for m in method_names}
    cand_sets: List[set[str]] = []

    solo_traj = mandatory["Solo-Fixed"]
    fixed_multi_traj = mandatory[fixed_multi_name]

    for i, rec in enumerate(test_raw):
        tid = rec.get("id", rec.get("question_id", f"{benchmark}_test_{i}"))
        text = format_task(benchmark, rec)
        embed_text = rec["question"] if benchmark == "hotpotqa" else f"{rec['question']} " + " ".join(rec.get("options", []))
        h_tok, m_x = encoder.encode_task_tokens(embed_text)
        h_tok, m_x = h_tok.cpu(), m_x.cpu()
        mean_emb = (h_tok * m_x.float().unsqueeze(-1)).sum(dim=0) / m_x.float().sum().clamp(min=1.0)
        test_items.append({"task_id": tid, "rec": rec, "task_text": text})
        cand_sets.append(build_candidate_ck_set(mean_emb, role_embs_unit, branch_schedule))

        decoded["Solo-Matched"].append(solo_traj)
        with torch.no_grad():
            p_multi = float(torch.sigmoid(router(mean_emb.unsqueeze(0))).item())
        decoded["B_Router"].append(fixed_multi_traj if p_multi >= router_thresh else solo_traj)
        for m_name in ["O_WholeGraph_1DGRU", "O_WholeGraph_FDAGNN", "P_1DGRU", "Prefix-MU-ARG"]:
            decoded[m_name].append(ar_models[m_name].greedy_decode(h_tok, m_x, raw_role_embs, lam_eval))

    # Print zero-API structural summary of decoded test trajectories
    total_unique_test_graphs = 0
    total_est_calls = 0
    for i in range(len(test_items)):
        cks = {}
        for m in method_names:
            ck = decoded[m][i].canonical_graph_key()
            cks[ck_to_str(ck)] = ck
        total_unique_test_graphs += len(cks)
        for ck in cks.values():
            n = len(ck[0])
            total_est_calls += 1 if n == 1 else (n + 1)

    print(
        f"[{benchmark}] Test decode summary: 160 tasks x 6 methods -> {total_unique_test_graphs} unique canonical graphs "
        f"(est {total_est_calls} API calls after cross-method dedup).",
        flush=True,
    )
    for m in method_names:
        probes = [compute_graph_probes(tr, role_embs_unit) for tr in decoded[m]]
        solo_r = float(np.mean([p["is_solo"] for p in probes]))
        avg_n = float(np.mean([p["num_nodes"] for p in probes]))
        mpr = float(np.mean([p["mpr"] for p in probes]))
        ucr = float(np.mean([p["ucr"] for p in probes]))
        ooc = float(np.mean([1.0 if ck_to_str(tr.canonical_graph_key()) not in cand_sets[i] else 0.0 for i, tr in enumerate(decoded[m])]))
        print(f"  [{m:20s}] Solo={solo_r:.3f} avgN={avg_n:.2f} MPR={mpr:.3f} UCR={ucr:.3f} OOC={ooc:.3f}", flush=True)

    if train_only:
        return {"benchmark": benchmark, "train_logs": train_logs, "unique_test_graphs": total_unique_test_graphs, "est_api_calls": total_est_calls}

    # Execute unique canonical graphs per test task with crash-safe JSONL cache
    test_cache_path = dom_dir / f"test_exec_cache_seed{seed}.jsonl"
    cached_exec: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if test_cache_path.exists():
        for line in test_cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cached_exec.setdefault(obj["task_id"], {})[obj["ck_str"]] = obj["res"]

    runner = AsyncLLMRunner(model=llm_name, temperature=0.2, max_tokens=1000, concurrency=concurrency)
    pending_jobs: List[Tuple[int, str, CanonicalGraphKey]] = []
    for i, item in enumerate(test_items):
        tid = item["task_id"]
        seen_t: set[str] = set()
        for m in method_names:
            ck = decoded[m][i].canonical_graph_key()
            cks = ck_to_str(ck)
            if cks in seen_t:
                continue
            seen_t.add(cks)
            if cks not in cached_exec.get(tid, {}):
                pending_jobs.append((i, cks, ck))

    print(f"[{benchmark}] Executing {len(pending_jobs)} uncached test graphs (cached={total_unique_test_graphs - len(pending_jobs)})...", flush=True)
    t_eval0 = time.time()
    batch_sz = 24
    for b0 in range(0, len(pending_jobs), batch_sz):
        batch = pending_jobs[b0 : b0 + batch_sz]
        coros = [
            execute_canonical_graph(runner, benchmark, test_items[idx]["task_text"], test_items[idx]["rec"], ck, id_to_role)
            for idx, _, ck in batch
        ]
        results = await asyncio.gather(*coros)
        with test_cache_path.open("a", encoding="utf-8") as f:
            for (idx, cks, _), res in zip(batch, results):
                tid = test_items[idx]["task_id"]
                cached_exec.setdefault(tid, {})[cks] = res
                f.write(json.dumps({"task_id": tid, "ck_str": cks, "res": res}, ensure_ascii=False) + "\n")
        done_n = min(b0 + batch_sz, len(pending_jobs))
        print(f"[{benchmark}] Test exec {done_n}/{len(pending_jobs)} done ({time.time()-t_eval0:.1f}s)", flush=True)

    # Assemble per-method metrics on fixed denominator N=160
    solo_results = [cached_exec[test_items[i]["task_id"]][ck_to_str(decoded["Solo-Matched"][i].canonical_graph_key())] for i in range(160)]
    method_summaries: Dict[str, Any] = {}
    per_task_u: Dict[str, List[float]] = {}
    per_task_score: Dict[str, List[float]] = {}

    for m in method_names:
        per_task_rows = []
        us, scores, ems, f1s, toks = [], [], [], [], []
        prr_flags, ntr_flags, ooc_flags, ooc_us = [], [], [], []
        probes_list = []

        for i in range(160):
            tid = test_items[i]["task_id"]
            tr = decoded[m][i]
            cks = ck_to_str(tr.canonical_graph_key())
            res = cached_exec[tid][cks]
            s_res = solo_results[i]

            sc = float(res["score"])
            em = float(res["em"])
            f1 = float(res["f1"])
            tk = int(res["total_tokens"])
            u = sc - lam_eval * tk / c_ref
            us.append(u)
            scores.append(sc)
            ems.append(em)
            f1s.append(f1)
            toks.append(tk)

            # Binary PRR / NTR relative to Solo-Matched (exact identity with delta EM / Acc)
            s_bin = 1 if float(s_res["em"]) >= 0.5 else 0
            m_bin = 1 if em >= 0.5 else 0
            prr_flags.append(1.0 if (s_bin == 0 and m_bin == 1) else 0.0)
            ntr_flags.append(1.0 if (s_bin == 1 and m_bin == 0) else 0.0)

            is_ooc = cks not in cand_sets[i]
            ooc_flags.append(1.0 if is_ooc else 0.0)
            if is_ooc:
                ooc_us.append(u - (float(s_res["score"]) - lam_eval * int(s_res["total_tokens"]) / c_ref))

            pr = compute_graph_probes(tr, role_embs_unit)
            probes_list.append(pr)
            per_task_rows.append({
                "task_id": tid,
                "trajectory": list(tr.steps),
                "canonical_key": cks,
                "score": sc,
                "em": em,
                "f1": f1,
                "total_tokens": tk,
                "utility": u,
                "is_ooc": is_ooc,
                **pr,
            })

        (dom_dir / f"eval_{m.lower()}_seed{seed}.json").write_text(
            json.dumps(per_task_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        per_task_u[m] = us
        per_task_score[m] = scores
        method_summaries[m] = {
            "score": float(np.mean(scores)),
            "em": float(np.mean(ems)),
            "f1": float(np.mean(f1s)),
            "avg_tokens": float(np.mean(toks)),
            "utility": float(np.mean(us)),
            "prr_all": float(np.mean(prr_flags)),
            "ntr_all": float(np.mean(ntr_flags)),
            "delta_bin_check": float(np.mean(ems) - np.mean([float(x["em"]) for x in solo_results])),
            "solo_rate": float(np.mean([p["is_solo"] for p in probes_list])),
            "avg_nodes": float(np.mean([p["num_nodes"] for p in probes_list])),
            "mpr": float(np.mean([p["mpr"] for p in probes_list])),
            "ucr": float(np.mean([p["ucr"] for p in probes_list])),
            "wcc": float(np.mean([p["wcc"] for p in probes_list])),
            "fcr": float(np.mean([p["fcr"] for p in probes_list])),
            "vol_sem": float(np.mean([p["vol_sem"] for p in probes_list])),
            "ooc_rate": float(np.mean(ooc_flags)),
            "ooc_count": len(ooc_us),
            "ooc_mean_u_gain_vs_solo": float(np.mean(ooc_us)) if ooc_us else 0.0,
        }

    # Paired bootstrap CIs for Prefix-MU-ARG vs key baselines
    comparisons = {}
    for base in ["Solo-Matched", "B_Router", "O_WholeGraph_1DGRU", "O_WholeGraph_FDAGNN", "P_1DGRU"]:
        comparisons[f"Prefix-MU-ARG_vs_{base}_U"] = paired_bootstrap_ci(per_task_u["Prefix-MU-ARG"], per_task_u[base], seed=seed)
        comparisons[f"Prefix-MU-ARG_vs_{base}_Score"] = paired_bootstrap_ci(per_task_score["Prefix-MU-ARG"], per_task_score[base], seed=seed)

    dom_summary = {
        "benchmark": benchmark,
        "n_test": 160,
        "c_ref_train32": c_ref,
        "lam_eval": lam_eval,
        "seed": seed,
        "train_logs": train_logs,
        "methods": method_summaries,
        "comparisons": comparisons,
        "per_task_u": per_task_u,
    }
    (dom_dir / "pilot_summary.json").write_text(json.dumps(dom_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return dom_summary


async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    all_dom: Dict[str, Any] = {}
    for bench in args.benchmarks:
        all_dom[bench] = await run_domain_stage_b(
            benchmark=bench,
            out_dir=out_dir,
            llm_name=args.llm,
            lam_eval=args.lam,
            concurrency=args.concurrency,
            seed=args.seed,
            train_only=args.train_only,
            reuse_ckpt=args.reuse_ckpt,
        )

    if args.train_only:
        print("\n[Stage B train-only dry-run complete.]", flush=True)
        return

    # Compute exact Stage B macro-average gate verdict (EXP_02_PREFIX_MU_PILOT.md §5)
    gate: Dict[str, Any] = {}
    if "hotpotqa" in all_dom and "mmlu_pro" in all_dom:
        methods = ["Solo-Matched", "B_Router", "O_WholeGraph_1DGRU", "O_WholeGraph_FDAGNN", "P_1DGRU", "Prefix-MU-ARG"]
        macro_u = {}
        for m in methods:
            macro_u[m] = 0.5 * (all_dom["hotpotqa"]["methods"][m]["utility"] + all_dom["mmlu_pro"]["methods"][m]["utility"])

        # Task-cluster bootstrap for equal-weight macro-average (resample 160 tasks per domain independently)
        rng = np.random.default_rng(args.seed)
        n_boot = 2000
        def macro_boot_ci(m_a: str, m_b: str) -> Dict[str, float]:
            d_hp = np.asarray(all_dom["hotpotqa"]["per_task_u"][m_a]) - np.asarray(all_dom["hotpotqa"]["per_task_u"][m_b])
            d_mm = np.asarray(all_dom["mmlu_pro"]["per_task_u"][m_a]) - np.asarray(all_dom["mmlu_pro"]["per_task_u"][m_b])
            i_hp = rng.integers(0, len(d_hp), size=(n_boot, len(d_hp)))
            i_mm = rng.integers(0, len(d_mm), size=(n_boot, len(d_mm)))
            boots = 0.5 * (d_hp[i_hp].mean(axis=1) + d_mm[i_mm].mean(axis=1))
            return {
                "mean_diff": float(0.5 * (d_hp.mean() + d_mm.mean())),
                "ci_low": float(np.percentile(boots, 2.5)),
                "ci_high": float(np.percentile(boots, 97.5)),
            }

        ci_vs_router = macro_boot_ci("Prefix-MU-ARG", "B_Router")
        ci_vs_whole = macro_boot_ci("Prefix-MU-ARG", "O_WholeGraph_FDAGNN")
        ci_vs_solo = macro_boot_ci("Prefix-MU-ARG", "Solo-Matched")

        hp_noninf = (all_dom["hotpotqa"]["methods"]["Prefix-MU-ARG"]["score"] - all_dom["hotpotqa"]["methods"]["Solo-Matched"]["score"]) >= -0.01
        mm_noninf = (all_dom["mmlu_pro"]["methods"]["Prefix-MU-ARG"]["score"] - all_dom["mmlu_pro"]["methods"]["Solo-Matched"]["score"]) >= -0.01

        point_beats_both = (macro_u["Prefix-MU-ARG"] > macro_u["B_Router"]) and (macro_u["Prefix-MU-ARG"] > macro_u["O_WholeGraph_FDAGNN"])
        ci_beats_one = (ci_vs_router["ci_low"] > 0.0) or (ci_vs_whole["ci_low"] > 0.0)
        stage_b_pass = bool(point_beats_both and ci_beats_one and hp_noninf and mm_noninf)

        gate = {
            "macro_u": macro_u,
            "macro_diff_vs_B_Router": ci_vs_router,
            "macro_diff_vs_O_WholeGraph_FDAGNN": ci_vs_whole,
            "macro_diff_vs_Solo_Matched": ci_vs_solo,
            "hotpotqa_noninferior_vs_solo": hp_noninf,
            "mmlu_pro_noninferior_vs_solo": mm_noninf,
            "point_beats_both": point_beats_both,
            "ci_lower_gt_0_at_least_one": ci_beats_one,
            "stage_b_pass": stage_b_pass,
        }
        print("\n=== STAGE B MACRO-AVERAGE GATE VERDICT ===", flush=True)
        print(json.dumps(gate, indent=2, ensure_ascii=False), flush=True)

    final_out = {
        "gate": gate,
        "domains": {k: {kk: vv for kk, vv in v.items() if kk != "per_task_u"} for k, v in all_dom.items()},
    }
    (out_dir / "stage_b_summary.json").write_text(json.dumps(final_out, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-02 Stage B: 6-method training & held-out evaluation")
    parser.add_argument("--benchmarks", nargs="+", default=["hotpotqa", "mmlu_pro"])
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "results/pilot_prefix_mu_arg"))
    parser.add_argument("--llm", type=str, default="qwen-flash")
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_only", action="store_true", help="Zero-API training & test decode dry-run")
    parser.add_argument("--reuse_ckpt", action="store_true", help="Load existing checkpoints if available")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
