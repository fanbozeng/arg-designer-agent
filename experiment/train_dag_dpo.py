"""Module 2: Cost-Aware Graph-DPO Training & Preference Pair Construction for ARG-Designer.

Cleanly upgrades positive-only Teacher-Forcing MLE to utility-weighted Direct Preference
Optimization over autoregressive communication topologies:
    L_total = L_MLE(G+) + alpha_dpo * L_CostDPO(G+, G-; beta, lambda)

Supports exact 4-row ablation via two orthogonal flags:
    - use_struct_dec (Module 1, in ARGDesigner): F-DAGNN + OrthoCov vs 1D GRU
    - use_graph_dpo  (Module 2, here):           Cost-Aware Graph-DPO vs Positive-Only MLE
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class GraphCandidate:
    """One executed candidate communication DAG G for a training task Q."""

    task_id: str
    graph: nx.DiGraph
    task_embedding: torch.Tensor  # [384]
    score: float
    total_tokens: int


@dataclass
class GraphPreferencePair:
    """Cost-aware preference pair (G+, G-) on the same task Q."""

    task_id: str
    pos_graph: nx.DiGraph
    neg_graph: nx.DiGraph
    task_embedding: torch.Tensor
    weight: float
    utility_gap: float
    pair_type: str  # "correctness" or "parsimony"


def compute_utility(score: float, total_tokens: int, lam: float, c_ref: float) -> float:
    return float(score) - float(lam) * float(total_tokens) / max(float(c_ref), 1.0)


def build_preference_pairs(
    candidates_by_task: Dict[str, Sequence[GraphCandidate]],
    lam: float = 0.05,
    c_ref: Optional[float] = None,
    min_margin: float = 0.015,
    max_pairs_per_task: int = 6,
) -> Tuple[List[GraphCandidate], List[GraphPreferencePair], float]:
    """Extract best positive graphs (for SFT) and cost-aware preference pairs (G+, G-) (for DPO).

    Returns:
        (positive_candidates, preference_pairs, c_ref_used)
    """
    all_toks = [c.total_tokens for cs in candidates_by_task.values() for c in cs if c.total_tokens > 0]
    c_ref_used = float(c_ref) if c_ref is not None else (float(np.mean(all_toks)) if all_toks else 1000.0)

    pos_candidates: List[GraphCandidate] = []
    pairs: List[GraphPreferencePair] = []

    for tid, cs in candidates_by_task.items():
        if not cs:
            continue
        scored = sorted(
            cs,
            key=lambda c: (compute_utility(c.score, c.total_tokens, lam, c_ref_used), c.score, -c.total_tokens),
            reverse=True,
        )
        # Keep top positive (or highest-utility if none > 0.5) for SFT positive-only MLE
        good = [c for c in scored if c.score >= 0.5]
        if good:
            pos_candidates.append(good[0])
        else:
            # Skip all-wrong tasks for SFT positive imitation, just like official ARG-Designer
            continue

        # Construct both correctness-contrast and parsimony-contrast pairs on task Q
        task_pairs: List[GraphPreferencePair] = []
        best_pos = good[0]
        u_pos = compute_utility(best_pos.score, best_pos.total_tokens, lam, c_ref_used)

        for cand in scored[1:]:
            u_neg = compute_utility(cand.score, cand.total_tokens, lam, c_ref_used)
            gap = u_pos - u_neg
            if gap < min_margin:
                continue
            ptype = "correctness" if (best_pos.score > cand.score + 1e-6) else "parsimony"
            w = float(max(0.1, min(1.5, gap)))
            task_pairs.append(
                GraphPreferencePair(
                    task_id=tid,
                    pos_graph=best_pos.graph,
                    neg_graph=cand.graph,
                    task_embedding=best_pos.task_embedding,
                    weight=w,
                    utility_gap=gap,
                    pair_type=ptype,
                )
            )
        # Prioritize largest-gap pairs up to max_pairs_per_task
        task_pairs.sort(key=lambda p: p.utility_gap, reverse=True)
        pairs.extend(task_pairs[:max_pairs_per_task])

    return pos_candidates, pairs, c_ref_used


def _stack_task_embs(embs: Sequence[torch.Tensor], device: torch.device) -> torch.Tensor:
    return torch.stack(
        [e.to(device).float() if isinstance(e, torch.Tensor) else torch.tensor(e, device=device, dtype=torch.float32) for e in embs],
        dim=0,
    )


def compute_cost_aware_dpo_loss(
    model: torch.nn.Module,
    ref_model: torch.nn.Module,
    pairs_batch: Sequence[GraphPreferencePair],
    device: torch.device,
    beta: float = 0.2,
    alpha_dpo: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute L_total = L_MLE(G+) + alpha_dpo * L_CostDPO(G+, G-) on a mini-batch of pairs."""
    pos_graphs = [p.pos_graph for p in pairs_batch]
    neg_graphs = [p.neg_graph for p in pairs_batch]
    task_embs = _stack_task_embs([p.task_embedding for p in pairs_batch], device=device)
    weights = torch.tensor([p.weight for p in pairs_batch], device=device, dtype=torch.float32)

    pos_logp, role_acc = model(pos_graphs, task_embs)
    neg_logp, _ = model(neg_graphs, task_embs)

    with torch.no_grad():
        ref_pos_logp, _ = ref_model(pos_graphs, task_embs)
        ref_neg_logp, _ = ref_model(neg_graphs, task_embs)

    # Exact sequence log-likelihood with conservative cDPO label smoothing (eps=0.05)
    # to prevent unbounded margin explosion on small datasets while preserving parsimony preference.
    delta = beta * ((pos_logp - ref_pos_logp) - (neg_logp - ref_neg_logp))
    eps = 0.05
    dpo_per_pair = -(1.0 - eps) * F.logsigmoid(delta) - eps * F.logsigmoid(-delta)
    loss_dpo = (weights * dpo_per_pair).sum() / weights.sum().clamp(min=1e-6)
    loss_mle = -pos_logp.mean()
    total_loss = loss_mle + alpha_dpo * loss_dpo

    pair_acc = float((delta > 0.0).float().mean().item())
    return total_loss, {
        "total": float(total_loss.item()),
        "mle": float(loss_mle.item()),
        "dpo": float(loss_dpo.item()),
        "margin": float(delta.mean().item()),
        "pair_acc": pair_acc,
        "role_acc": float(role_acc),
    }


def train_dag_dpo(
    model: torch.nn.Module,
    pos_candidates: Sequence[GraphCandidate],
    pref_pairs: Sequence[GraphPreferencePair],
    use_graph_dpo: bool = True,
    sft_epochs: int = 30,
    dpo_epochs: int = 25,
    lr_sft: float = 1e-3,
    lr_dpo: float = 3e-4,
    beta: float = 0.2,
    alpha_dpo: float = 1.0,
    batch_size: int = 8,
    seed: int = 42,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Two-stage training: (1) Positive-Only SFT warmup; (2) Optional Cost-Aware Graph-DPO."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(getattr(model.args, "device", "cpu"))
    model.to(device)

    # Stage 1: Positive-Only SFT Warmup (identical to official ARG-Designer when use_graph_dpo=False)
    opt_sft = torch.optim.AdamW(model.parameters(), lr=lr_sft, weight_decay=1e-4)
    pos_list = list(pos_candidates)
    sft_last_loss = 0.0
    for ep in range(1, sft_epochs + 1):
        model.train()
        random.shuffle(pos_list)
        ep_losses = []
        for i in range(0, len(pos_list), batch_size):
            batch = pos_list[i : i + batch_size]
            if not batch:
                continue
            opt_sft.zero_grad()
            graphs = [c.graph for c in batch]
            embs = _stack_task_embs([c.task_embedding for c in batch], device=device)
            log_ll, _ = model(graphs, embs)
            loss = -log_ll.mean()
            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_sft.step()
            ep_losses.append(float(loss.item()))
        sft_last_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        if verbose and (ep == 1 or ep % 10 == 0 or ep == sft_epochs):
            print(f"  [SFT ep {ep:02d}/{sft_epochs}] loss={sft_last_loss:.4f}")

    stats: Dict[str, Any] = {
        "use_struct_dec": bool(getattr(model, "use_struct_dec", False)),
        "use_graph_dpo": bool(use_graph_dpo),
        "n_pos": len(pos_list),
        "n_pairs": len(pref_pairs),
        "sft_final_loss": round(sft_last_loss, 4),
    }

    if (not use_graph_dpo) or len(pref_pairs) == 0:
        model.eval()
        return stats

    # Stage 2: Cost-Aware Graph-DPO with frozen SFT reference policy
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    opt_dpo = torch.optim.AdamW(model.parameters(), lr=lr_dpo, weight_decay=1e-2)
    pair_list = list(pref_pairs)
    last_metrics: Dict[str, float] = {}

    for ep in range(1, dpo_epochs + 1):
        model.train()
        random.shuffle(pair_list)
        ep_logs: List[Dict[str, float]] = []
        for i in range(0, len(pair_list), batch_size):
            batch = pair_list[i : i + batch_size]
            if not batch:
                continue
            opt_dpo.zero_grad()
            loss, m = compute_cost_aware_dpo_loss(
                model, ref_model, batch, device=device, beta=beta, alpha_dpo=alpha_dpo
            )
            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_dpo.step()
            ep_logs.append(m)
        if ep_logs:
            last_metrics = {k: float(np.mean([x[k] for x in ep_logs])) for k in ep_logs[0]}
        if verbose and (ep == 1 or ep % 5 == 0 or ep == dpo_epochs):
            print(
                f"  [DPO ep {ep:02d}/{dpo_epochs}] total={last_metrics.get('total', 0):.4f} "
                f"dpo={last_metrics.get('dpo', 0):.4f} margin={last_metrics.get('margin', 0):+.4f} "
                f"pair_acc={last_metrics.get('pair_acc', 0)*100:.1f}%"
            )

    model.eval()
    stats["dpo_final"] = {k: round(v, 4) for k, v in last_metrics.items()}
    return stats
