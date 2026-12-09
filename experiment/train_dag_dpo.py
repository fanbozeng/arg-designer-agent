"""Module 2 (v1 & v2 Tier 1): Cost-Aware Lexicographic Graph-DPO + DPOP + DAG Augmentation + 5-Fold CV.

Cleanly upgrades positive-only Teacher-Forcing MLE to utility-weighted Direct Preference
Optimization over autoregressive communication topologies:
    - v1 (EXP-07): Cost-Aware cDPO (eps=0.05)
    - v2 (Tier 1):
        1. Lexicographic Tiered Weighting (Pass/Fail main w in [0.5, 1.0], Pass/Pass aux w in [0.02, 0.10])
           + Tie Filtering
        2. DPOP Positive-Probability Guard (-lam_pop * max(0, log pi_ref(G+) - log pi_theta(G+)))
           + Chosen Log-Prob Displacement monitoring
        3. Exact Equivalent DAG Topological-Order Permutation Augmentation (0 API cost)
        4. Task-Grouped 5-Fold Cross-Validation for hyperparameter & early-stop selection (0 API cost)
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    pair_type: str  # "correctness" (Pass/Fail) or "parsimony" (Pass/Pass)


def compute_utility(score: float, total_tokens: int, lam: float, c_ref: float) -> float:
    return float(score) - float(lam) * float(total_tokens) / max(float(c_ref), 1.0)


def augment_dag_topological_orders(
    G: nx.DiGraph,
    max_perms: int = 3,
    seed: int = 42,
) -> List[nx.DiGraph]:
    """Generate up to `max_perms` equivalent relabeled DAGs via valid topological orders (0 API cost).

    Preserves every node attribute (`role`, `role_embedding`) and every directed edge `(u, v)` with `u < v`.
    Pure chains have only 1 topological order and are returned once without artificial duplication.
    """
    if G.number_of_nodes() <= 1 or not nx.is_directed_acyclic_graph(G):
        return [G]

    # Collect up to 24 valid topological sorts (fast for n <= 6) then sample up to max_perms
    perms: List[List[Any]] = []
    try:
        for p in nx.all_topological_sorts(G):
            perms.append(list(p))
            if len(perms) >= 24:
                break
    except nx.NetworkXUnfeasible:
        return [G]

    if len(perms) <= 1:
        return [G]

    rng = random.Random(seed)
    chosen = [perms[0]]
    others = perms[1:]
    rng.shuffle(others)
    chosen.extend(others[: max(0, max_perms - 1)])

    out_graphs: List[nx.DiGraph] = []
    for perm in chosen:
        mapping = {old_n: new_i for new_i, old_n in enumerate(perm)}
        H = nx.DiGraph()
        for old_n in perm:
            H.add_node(mapping[old_n], **copy.deepcopy(G.nodes[old_n]))
        for u, v, edata in G.edges(data=True):
            nu, nv = mapping[u], mapping[v]
            if nu < nv:
                H.add_edge(nu, nv, **copy.deepcopy(edata))
        out_graphs.append(H)
    return out_graphs


def build_preference_pairs(
    candidates_by_task: Dict[str, Sequence[GraphCandidate]],
    lam: float = 0.05,
    c_ref: Optional[float] = None,
    min_margin: float = 0.015,
    max_pairs_per_task: int = 6,
    lexicographic: bool = False,
    w_main: float = 1.0,
    w_aux: float = 0.1,
    dag_aug_perms: int = 1,
    seed: int = 42,
) -> Tuple[List[GraphCandidate], List[GraphPreferencePair], float]:
    """Extract best positive graphs (for SFT) and preference pairs (G+, G-) (for DPO).

    When `lexicographic=True` (Tier 1 v2):
      - Pass/Fail (correctness) pairs get main-track weight in [0.5 * w_main, 1.0 * w_main]
      - Pass/Pass (parsimony) pairs get conservative aux-track weight in [0.2 * w_aux, 1.0 * w_aux]
      - Weak-signal ties (< min_margin) and both-fail pairs are strictly dropped.
    When `dag_aug_perms > 1`:
      - Equivalent valid topological permutations are added for branching DAGs (0 API cost).
    """
    all_toks = [c.total_tokens for cs in candidates_by_task.values() for c in cs if c.total_tokens > 0]
    c_ref_used = float(c_ref) if c_ref is not None else (float(np.mean(all_toks)) if all_toks else 1000.0)

    pos_candidates: List[GraphCandidate] = []
    pairs: List[GraphPreferencePair] = []

    for t_idx, (tid, cs) in enumerate(candidates_by_task.items()):
        if not cs:
            continue
        if lexicographic:
            # Strict lexicographic ranking: correctness/score first, lower tokens second
            scored = sorted(
                cs,
                key=lambda c: (round(c.score, 4), -c.total_tokens),
                reverse=True,
            )
        else:
            scored = sorted(
                cs,
                key=lambda c: (compute_utility(c.score, c.total_tokens, lam, c_ref_used), c.score, -c.total_tokens),
                reverse=True,
            )

        good = [c for c in scored if c.score >= 0.5]
        if not good:
            continue

        best_pos = good[0]
        pos_aug_graphs = (
            augment_dag_topological_orders(best_pos.graph, max_perms=dag_aug_perms, seed=seed + t_idx)
            if dag_aug_perms > 1
            else [best_pos.graph]
        )
        for g_aug in pos_aug_graphs:
            pos_candidates.append(
                GraphCandidate(
                    task_id=best_pos.task_id,
                    graph=g_aug,
                    task_embedding=best_pos.task_embedding,
                    score=best_pos.score,
                    total_tokens=best_pos.total_tokens,
                )
            )

        task_pairs: List[GraphPreferencePair] = []
        u_pos = compute_utility(best_pos.score, best_pos.total_tokens, lam, c_ref_used)

        for cand in scored[1:]:
            u_neg = compute_utility(cand.score, cand.total_tokens, lam, c_ref_used)
            gap = u_pos - u_neg
            score_gap = best_pos.score - cand.score

            if lexicographic:
                if score_gap > 1e-4:
                    # Pass/Fail (or continuous higher-score) main track
                    if score_gap < min_margin:
                        continue
                    ptype = "correctness"
                    w = float(w_main * (0.5 + 0.5 * min(1.0, score_gap)))
                else:
                    # Pass/Pass parsimony aux track: only when both pass and pos is strictly cheaper
                    tok_save_ratio = float(cand.total_tokens - best_pos.total_tokens) / max(c_ref_used, 1.0)
                    if tok_save_ratio < min_margin:
                        continue
                    ptype = "parsimony"
                    w = float(w_aux * max(0.2, min(1.0, tok_save_ratio)))
            else:
                if gap < min_margin:
                    continue
                ptype = "correctness" if (score_gap > 1e-6) else "parsimony"
                w = float(max(0.1, min(1.5, gap)))

            # Attach augmented positive topological variants with 1/K weight normalization
            # so multi-branch graphs (e.g. Star-4) are not over-weighted relative to chains.
            k_aug = max(1, len(pos_aug_graphs))
            w_norm = float(w) / float(k_aug)
            for g_pos_var in pos_aug_graphs:
                task_pairs.append(
                    GraphPreferencePair(
                        task_id=tid,
                        pos_graph=g_pos_var,
                        neg_graph=cand.graph,
                        task_embedding=best_pos.task_embedding,
                        weight=w_norm,
                        utility_gap=max(gap, score_gap),
                        pair_type=ptype,
                    )
                )

        # Keep highest-priority pairs (correctness first when lexicographic)
        if lexicographic:
            task_pairs.sort(key=lambda p: (1 if p.pair_type == "correctness" else 0, p.weight, p.utility_gap), reverse=True)
        else:
            task_pairs.sort(key=lambda p: p.utility_gap, reverse=True)
        pairs.extend(task_pairs[: max_pairs_per_task * max(1, dag_aug_perms)])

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
    beta: float = 0.15,
    alpha_dpo: float = 1.0,
    lam_pop: float = 0.0,
    label_smoothing: float = 0.05,
    alpha_mle: float = 0.1,
    dpo_pair_types: Optional[set[str]] = None,
    mle_pair_types: Optional[set[str]] = None,
    loss_normalization: str = "weight_sum",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute weighted MLE anchoring plus weighted DPOP-cDPO on a pair batch."""
    pos_graphs = [p.pos_graph for p in pairs_batch]
    neg_graphs = [p.neg_graph for p in pairs_batch]
    task_embs = _stack_task_embs([p.task_embedding for p in pairs_batch], device=device)
    weights = torch.tensor([p.weight for p in pairs_batch], device=device, dtype=torch.float32)

    pos_logp, role_acc = model(pos_graphs, task_embs)
    neg_logp, _ = model(neg_graphs, task_embs)

    with torch.no_grad():
        ref_pos_logp, _ = ref_model(pos_graphs, task_embs)
        ref_neg_logp, _ = ref_model(neg_graphs, task_embs)

    pos_diff = pos_logp - ref_pos_logp
    neg_diff = neg_logp - ref_neg_logp

    # DPOP positive-probability guard: penalize whenever chosen log-prob drops below reference policy
    pop_penalty = F.relu(-pos_diff) if lam_pop > 0.0 else torch.zeros_like(pos_diff)
    delta = beta * (pos_diff - neg_diff - lam_pop * pop_penalty)

    eps = float(label_smoothing)
    dpo_per_pair = -(1.0 - eps) * F.logsigmoid(delta) - eps * F.logsigmoid(-delta)
    dpo_mask = torch.tensor(
        [dpo_pair_types is None or pair.pair_type in dpo_pair_types for pair in pairs_batch],
        device=device,
        dtype=torch.bool,
    )
    mle_mask = torch.tensor(
        [mle_pair_types is None or pair.pair_type in mle_pair_types for pair in pairs_batch],
        device=device,
        dtype=torch.bool,
    )
    dpo_weights = weights * dpo_mask
    mle_weights = weights * mle_mask
    if loss_normalization == "weight_sum":
        dpo_denominator = dpo_weights.sum().clamp(min=1e-6)
        mle_denominator = mle_weights.sum().clamp(min=1e-6)
    elif loss_normalization == "batch_size":
        dpo_denominator = mle_denominator = float(max(len(pairs_batch), 1))
    else:
        raise ValueError(f"Unsupported loss normalization: {loss_normalization}")
    loss_dpo = (dpo_weights * dpo_per_pair).sum() / dpo_denominator
    loss_mle = (mle_weights * -pos_logp).sum() / mle_denominator
    total_loss = alpha_mle * loss_mle + alpha_dpo * loss_dpo

    raw_margin = pos_diff - neg_diff
    active_dpo_count = int(dpo_mask.sum().item())
    active_mle_count = int(mle_mask.sum().item())
    if active_dpo_count:
        pair_acc = float((raw_margin[dpo_mask] > 0.0).float().mean().item())
        chosen_delta = float(pos_diff[dpo_mask].mean().item())
        dpo_margin = float(delta[dpo_mask].mean().item())
    else:
        pair_acc = 0.0
        chosen_delta = 0.0
        dpo_margin = 0.0

    return total_loss, {
        "total": float(total_loss.item()),
        "mle": float(loss_mle.item()),
        "weighted_mle": float((alpha_mle * loss_mle).item()),
        "dpo": float(loss_dpo.item()),
        "margin": dpo_margin,
        "pair_acc": pair_acc,
        "chosen_logp_delta": chosen_delta,
        "role_acc": float(role_acc),
        "active_dpo_pairs": float(active_dpo_count),
        "active_mle_pairs": float(active_mle_count),
    }


@torch.no_grad()
def evaluate_dpo_on_val_pairs(
    model: torch.nn.Module,
    ref_model: torch.nn.Module,
    val_pairs: Sequence[GraphPreferencePair],
    device: torch.device,
    beta: float = 0.15,
    alpha_dpo: float = 1.0,
    lam_pop: float = 0.0,
    label_smoothing: float = 0.05,
    alpha_mle: float = 0.1,
    dpo_pair_types: Optional[set[str]] = None,
    mle_pair_types: Optional[set[str]] = None,
    loss_normalization: str = "weight_sum",
) -> Dict[str, float]:
    """Zero-API validation diagnostics: pair_acc, main_pair_acc, chosen_logp_delta, val_loss."""
    if not val_pairs:
        return {"val_loss": 0.0, "val_pair_acc": 0.0, "val_main_acc": 0.0, "val_chosen_delta": 0.0}
    model.eval()
    ref_model.eval()
    _, m = compute_cost_aware_dpo_loss(
        model, ref_model, val_pairs, device=device, beta=beta, alpha_dpo=alpha_dpo, lam_pop=lam_pop, label_smoothing=label_smoothing, alpha_mle=alpha_mle, dpo_pair_types=dpo_pair_types, mle_pair_types=mle_pair_types, loss_normalization=loss_normalization
    )
    main_pairs = [p for p in val_pairs if p.pair_type == "correctness"]
    if main_pairs:
        _, mm = compute_cost_aware_dpo_loss(
            model, ref_model, main_pairs, device=device, beta=beta, alpha_dpo=alpha_dpo, lam_pop=lam_pop, label_smoothing=label_smoothing, alpha_mle=alpha_mle, dpo_pair_types=dpo_pair_types, mle_pair_types=mle_pair_types, loss_normalization=loss_normalization
        )
        main_acc = mm["pair_acc"]
        main_chosen_delta = mm["chosen_logp_delta"]
    else:
        main_acc = m["pair_acc"]
        main_chosen_delta = m["chosen_logp_delta"]
    return {
        "val_loss": m["total"],
        "val_pair_acc": m["pair_acc"],
        "val_main_acc": main_acc,
        "val_chosen_delta": m["chosen_logp_delta"],
        "val_main_chosen_delta": main_chosen_delta,
    }


def train_dag_dpo(
    model: torch.nn.Module,
    pos_candidates: Sequence[GraphCandidate],
    pref_pairs: Sequence[GraphPreferencePair],
    use_graph_dpo: bool = True,
    sft_epochs: int = 30,
    dpo_epochs: int = 15,
    lr_sft: float = 1e-3,
    lr_dpo: float = 1e-4,
    beta: float = 0.15,
    alpha_dpo: float = 1.0,
    lam_pop: float = 0.0,
    label_smoothing: float = 0.05,
    alpha_mle: float = 0.1,
    batch_size: int = 8,
    seed: int = 42,
    verbose: bool = False,
    val_pairs: Optional[Sequence[GraphPreferencePair]] = None,
    eval_checkpoints: Optional[Sequence[int]] = None,
    on_sft_complete: Optional[Callable[[torch.nn.Module], None]] = None,
    on_epoch_complete: Optional[Callable[[torch.nn.Module, int, Dict[str, float], Optional[Dict[str, float]]], None]] = None,
    dpo_pair_types: Optional[set[str]] = None,
    mle_pair_types: Optional[set[str]] = None,
    pair_batch_sampler: Optional[Callable[[Sequence[GraphPreferencePair], int, int], Sequence[Sequence[GraphPreferencePair]]]] = None,
    loss_normalization: str = "weight_sum",
    on_batch_complete: Optional[Callable[[int, int, Sequence[GraphPreferencePair], Dict[str, float], float], None]] = None,
) -> Dict[str, Any]:
    """Two-stage training: (1) Positive-Only SFT warmup; (2) Optional Cost-Aware DPOP-cDPO."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(getattr(model.args, "device", "cpu"))
    model.to(device)

    # Stage 1: Positive-Only SFT Warmup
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
        "alpha_mle": float(alpha_mle),
        "loss_normalization": loss_normalization,
        "n_pos": len(pos_list),
        "n_pairs": len(pref_pairs),
        "sft_final_loss": round(sft_last_loss, 4),
    }

    if on_sft_complete is not None:
        model.eval()
        on_sft_complete(model)

    if (not use_graph_dpo) or len(pref_pairs) == 0:
        model.eval()
        return stats

    # Stage 2: Cost-Aware DPOP-cDPO with frozen SFT reference policy
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    opt_dpo = torch.optim.AdamW(model.parameters(), lr=lr_dpo, weight_decay=1e-2)
    pair_list = list(pref_pairs)
    last_metrics: Dict[str, float] = {}
    val_history: Dict[int, Dict[str, float]] = {}

    for ep in range(1, dpo_epochs + 1):
        model.train()
        if pair_batch_sampler is None:
            random.shuffle(pair_list)
            pair_batches = [pair_list[i : i + batch_size] for i in range(0, len(pair_list), batch_size)]
        else:
            pair_batches = pair_batch_sampler(pair_list, ep, seed)
        ep_logs: List[Dict[str, float]] = []
        for batch in pair_batches:
            if not batch:
                continue
            opt_dpo.zero_grad()
            loss, m = compute_cost_aware_dpo_loss(
                model,
                ref_model,
                batch,
                device=device,
                beta=beta,
                alpha_dpo=alpha_dpo,
                lam_pop=lam_pop,
                label_smoothing=label_smoothing,
                alpha_mle=alpha_mle,
                dpo_pair_types=dpo_pair_types,
                mle_pair_types=mle_pair_types,
                loss_normalization=loss_normalization,
            )
            if m["active_dpo_pairs"] == 0 and m["active_mle_pairs"] == 0:
                continue
            if torch.isnan(loss):
                continue
            loss.backward()
            grad_norm_before_clip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt_dpo.step()
            ep_logs.append(m)
            if on_batch_complete is not None:
                on_batch_complete(ep, len(ep_logs), batch, m, grad_norm_before_clip)
        if ep_logs:
            last_metrics = {k: float(np.mean([x[k] for x in ep_logs])) for k in ep_logs[0]}
            active_dpo_total = sum(x["active_dpo_pairs"] for x in ep_logs)
            if active_dpo_total:
                for metric_name in ("pair_acc", "chosen_logp_delta", "margin"):
                    last_metrics[metric_name] = float(
                        sum(x[metric_name] * x["active_dpo_pairs"] for x in ep_logs)
                        / active_dpo_total
                    )

        if val_pairs is not None and (eval_checkpoints is None or ep in eval_checkpoints or ep == dpo_epochs):
            val_history[ep] = evaluate_dpo_on_val_pairs(
                model,
                ref_model,
                val_pairs,
                device=device,
                beta=beta,
                alpha_dpo=alpha_dpo,
                lam_pop=lam_pop,
                label_smoothing=label_smoothing,
                alpha_mle=alpha_mle,
                dpo_pair_types=dpo_pair_types,
                mle_pair_types=mle_pair_types,
                loss_normalization=loss_normalization,
            )

        if on_epoch_complete is not None:
            model.eval()
            on_epoch_complete(model, ep, last_metrics, val_history.get(ep))

        if verbose and (ep == 1 or ep % 5 == 0 or ep == dpo_epochs):
            print(
                f"  [DPO ep {ep:02d}/{dpo_epochs}] total={last_metrics.get('total', 0):.4f} "
                f"dpo={last_metrics.get('dpo', 0):.4f} margin={last_metrics.get('margin', 0):+.4f} "
                f"chosen_d={last_metrics.get('chosen_logp_delta', 0):+.4f} "
                f"pair_acc={last_metrics.get('pair_acc', 0)*100:.1f}%"
            )

    model.eval()
    stats["dpo_final"] = {k: round(v, 4) for k, v in last_metrics.items()}
    if val_history:
        stats["val_history"] = val_history
    return stats


def run_5fold_cv_select(
    cands_by_task: Dict[str, Sequence[GraphCandidate]],
    model_factory: Callable[[], torch.nn.Module],
    hparam_grid: Sequence[Dict[str, Any]],
    eval_epochs: Sequence[int] = (5, 10, 15, 20),
    n_folds: int = 5,
    lam: float = 0.05,
    lexicographic: bool = True,
    dag_aug_perms: int = 3,
    sft_epochs: int = 30,
    seed: int = 42,
) -> Dict[str, Any]:
    """Task-grouped K-fold CV strictly inside training tasks (0 API calls, 0 test leakage).

    Selects best (beta, lr_dpo, lam_pop, dpo_epochs) by:
      1. Hard displacement guard: mean val_chosen_delta >= -0.10 (fallback to best available if all < -0.10)
      2. Maximize 0.6 * val_main_acc + 0.4 * val_pair_acc
      3. Tie-break by lowest val_loss
    """
    tids = sorted(cands_by_task.keys())
    rng = random.Random(seed)
    rng.shuffle(tids)
    folds: List[List[str]] = [tids[i::n_folds] for i in range(n_folds)]
    max_dpo_ep = max(eval_epochs)

    cv_records: List[Dict[str, Any]] = []
    for hp in hparam_grid:
        beta = float(hp["beta"])
        lr_dpo = float(hp["lr_dpo"])
        lam_pop = float(hp["lam_pop"])

        per_ep_metrics: Dict[int, List[Dict[str, float]]] = {ep: [] for ep in eval_epochs}
        for f_idx in range(n_folds):
            val_tids = set(folds[f_idx])
            tr_dict = {t: cands_by_task[t] for t in tids if t not in val_tids}
            va_dict = {t: cands_by_task[t] for t in tids if t in val_tids}

            tr_pos, tr_pairs, c_ref = build_preference_pairs(
                tr_dict,
                lam=lam,
                lexicographic=lexicographic,
                dag_aug_perms=dag_aug_perms,
                seed=seed + f_idx,
            )
            # No augmentation on validation pairs to keep validation strictly clean
            _, va_pairs, _ = build_preference_pairs(
                va_dict,
                lam=lam,
                c_ref=c_ref,
                lexicographic=lexicographic,
                dag_aug_perms=1,
                seed=seed + f_idx,
            )
            if not tr_pos or not tr_pairs or not va_pairs:
                continue

            m = model_factory()
            st = train_dag_dpo(
                m,
                tr_pos,
                tr_pairs,
                use_graph_dpo=True,
                sft_epochs=sft_epochs,
                dpo_epochs=max_dpo_ep,
                lr_sft=1e-3,
                lr_dpo=lr_dpo,
                beta=beta,
                alpha_dpo=1.0,
                lam_pop=lam_pop,
                batch_size=8,
                seed=seed + f_idx,
                verbose=False,
                val_pairs=va_pairs,
                eval_checkpoints=eval_epochs,
            )
            vh = st.get("val_history", {})
            for ep in eval_epochs:
                if ep in vh:
                    per_ep_metrics[ep].append(vh[ep])

        for ep in eval_epochs:
            rows = per_ep_metrics[ep]
            if not rows:
                continue
            mean_pair_acc = float(np.mean([r["val_pair_acc"] for r in rows]))
            mean_main_acc = float(np.mean([r["val_main_acc"] for r in rows]))
            mean_chosen_d = float(np.mean([r["val_chosen_delta"] for r in rows]))
            mean_loss = float(np.mean([r["val_loss"] for r in rows]))
            composite = 0.6 * mean_main_acc + 0.4 * mean_pair_acc
            cv_records.append(
                {
                    "beta": beta,
                    "lr_dpo": lr_dpo,
                    "lam_pop": lam_pop,
                    "dpo_epochs": int(ep),
                    "val_pair_acc": round(mean_pair_acc, 4),
                    "val_main_acc": round(mean_main_acc, 4),
                    "val_chosen_delta": round(mean_chosen_d, 4),
                    "val_loss": round(mean_loss, 4),
                    "composite_acc": round(composite, 4),
                    "passes_pop_guard": bool(mean_chosen_d >= -0.10),
                }
            )

    safe = [r for r in cv_records if r["passes_pop_guard"]]
    pool = safe if safe else cv_records
    best = max(pool, key=lambda r: (r["composite_acc"], -r["val_loss"])) if pool else {}
    return {"best": best, "all_records": cv_records}
