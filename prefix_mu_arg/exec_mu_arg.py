"""EXEC-MU-ARG: Execution-Aware Marginal-Utility Autoregressive Graph Expansion.

Core components:
1. Logprob confidence & answer-span entropy extraction (zero extra API cost).
2. Orthogonal role selection conditioned on task relevance & role subspace coverage.
3. Exec-OrthoCov: Tikhonov-damped orthogonal semantic residual over LIVE agent rationales.
4. Confidence-weighted majority voting & structured 3-action online state representation
   (STOP / EXPAND_PARALLEL / EXPAND_VERIFY).
5. Exact offline Bellman Q* backup over online execution states + regularized Residual Q-Policy
   with ablation switches (use_logprobs, use_verify, use_orthocov).
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTION_STOP = 0
ACTION_PARALLEL = 1
ACTION_VERIFY = 2
ACTION_NAMES = {ACTION_STOP: "STOP", ACTION_PARALLEL: "EXPAND_PARALLEL", ACTION_VERIFY: "EXPAND_VERIFY"}

# Domain-general equal-capability Cognitive-Strategy Role Pool (Role 0 stays Knowlegable Expert anchor)
COGNITIVE_HELPER_ROLES: Dict[str, str] = {
    "Formal Deductive Reasoner": (
        "You solve problems strictly from formal definitions, laws, and step-by-step deductive reasoning. "
        "Never skip intermediate derivations or rely on intuition alone. Verify every calculation and logical "
        "transition explicitly before concluding."
    ),
    "Alternative-Path Solver": (
        "You solve problems by deliberately using an independent alternative method—such as process of elimination, "
        "counterexamples, boundary-value substitution, or backward verification—so your derivation does not share "
        "the same blind spots as a standard forward attempt."
    ),
    "Trap & Edge-Case Auditor": (
        "You are a careful analytical problem solver who first inspects the question for subtle traps, negations, "
        "unit conversions, scope qualifiers, and common misconceptions, then derives the rigorously verified answer."
    ),
    "First-Principles Synthesizer": (
        "You break complex problems down to their fundamental first principles, isolate the core causal or "
        "mathematical relationship from distracting details, and build the exact solution cleanly from the ground up."
    ),
}


# ---------------------------------------------------------------------------
# 1. Logprobs Confidence & Answer-Span Entropy Extraction
# ---------------------------------------------------------------------------
def extract_logprob_stats(
    logprobs_content: Optional[Sequence[Dict[str, Any]]],
    completion_tokens: int,
    tail_k: int = 16,
) -> Dict[str, float]:
    """Extract robust token-level confidence & answer-span entropy from OpenAI logprobs payload.

    Each item in `logprobs_content` is expected to be a dict with:
        {"token": str, "logprob": float, "top_logprobs": [{"token": str, "logprob": float}, ...]}
    """
    if not logprobs_content:
        return {
            "mean_lp": -0.5,
            "p05_lp": -2.0,
            "ans_lp": -0.5,
            "ans_entropy": 0.5,
            "ans_margin": 0.5,
            "len_norm": min(float(completion_tokens) / 1000.0, 2.0),
        }

    all_lps = [float(tok.get("logprob", -0.5)) for tok in logprobs_content]
    mean_lp = float(np.mean(all_lps))
    p05_lp = float(np.percentile(all_lps, 5))

    # Focus on final answer span (tail_k non-whitespace/non-punct tokens at the end)
    tail = list(logprobs_content[-tail_k:])
    ans_lps: List[float] = []
    entropies: List[float] = []
    margins: List[float] = []

    for tok in tail:
        lp = float(tok.get("logprob", -0.5))
        ans_lps.append(lp)
        tops = tok.get("top_logprobs") or []
        if tops:
            probs = [math.exp(max(float(t.get("logprob", -20.0)), -20.0)) for t in tops]
            s_p = sum(probs)
            if s_p > 0:
                # Account for residual probability mass outside top-k
                rem = max(0.0, 1.0 - s_p)
                ent = -sum(p * math.log(max(p, 1e-12)) for p in probs)
                if rem > 1e-6:
                    ent -= rem * math.log(rem)
                entropies.append(ent)
                probs_sorted = sorted(probs, reverse=True)
                p1 = probs_sorted[0]
                p2 = probs_sorted[1] if len(probs_sorted) > 1 else rem
                margins.append(max(0.0, p1 - p2))
            else:
                entropies.append(0.5)
                margins.append(0.5)
        else:
            p1 = math.exp(max(lp, -20.0))
            entropies.append(-p1 * math.log(max(p1, 1e-12)))
            margins.append(max(0.0, 2.0 * p1 - 1.0))

    return {
        "mean_lp": max(mean_lp, -5.0),
        "p05_lp": max(p05_lp, -8.0),
        "ans_lp": max(float(np.mean(ans_lps)), -5.0),
        "ans_entropy": min(float(np.mean(entropies)), 3.0),
        "ans_margin": float(np.mean(margins)),
        "len_norm": min(float(completion_tokens) / 1000.0, 2.0),
    }


# ---------------------------------------------------------------------------
# 2. Orthogonal Role Ordering & Exec-OrthoCov Rationale Residual
# ---------------------------------------------------------------------------
def select_orthogonal_role_order(
    task_emb: torch.Tensor,
    role_embs: torch.Tensor,
    anchor_role_id: int,
    max_nodes: int = 5,
    eta: float = 1e-3,
) -> List[int]:
    """Select deterministic [anchor, r_1, ..., r_{max_nodes-1}] maximizing relevance x orthogonal residual."""
    R = role_embs.shape[0]
    e_unit = F.normalize(role_embs.float(), p=2, dim=-1)
    t_unit = F.normalize(task_emb.float().unsqueeze(0), p=2, dim=-1).squeeze(0)
    sims = (e_unit @ t_unit).clamp(min=0.05)  # [R]

    selected = [int(anchor_role_id)]
    for _ in range(1, min(max_nodes, R)):
        S = e_unit[selected]  # [k, d]
        k = S.shape[0]
        gram = S @ S.T + eta * torch.eye(k, dtype=S.dtype, device=S.device)
        # Orthogonal residual norm for every candidate role r
        proj_coeff = torch.linalg.solve(gram, S @ e_unit.T)  # [k, R]
        proj = (S.T @ proj_coeff).T  # [R, d]
        res_norm = torch.linalg.norm(e_unit - proj, dim=-1)  # [R]
        score = sims * res_norm
        for used in selected:
            score[used] = -1e9
        best_r = int(torch.argmax(score).item())
        selected.append(best_r)
    return selected


def compute_exec_orthocov_residual(
    resp_embs_unit: Sequence[torch.Tensor],
    eta: float = 1e-3,
) -> float:
    """Compute Tikhonov-damped orthogonal semantic residual of the latest rationale vs prior rationales.

    Returns delta_t in [0, 1]. At t=1 (single rationale), returns 1.0.
    """
    t = len(resp_embs_unit)
    if t <= 1:
        return 1.0
    prior = torch.stack([e.float() for e in resp_embs_unit[:-1]], dim=0)  # [t-1, d]
    cur = resp_embs_unit[-1].float()  # [d]
    k = prior.shape[0]
    gram = prior @ prior.T + eta * torch.eye(k, dtype=prior.dtype, device=prior.device)
    coeff = torch.linalg.solve(gram, prior @ cur)  # [t-1]
    proj = prior.T @ coeff  # [d]
    res = torch.linalg.norm(cur - proj).item()
    return float(max(0.0, min(1.0, res)))


# ---------------------------------------------------------------------------
# 3. Confidence-Weighted Majority Voting & Live State Representation
# ---------------------------------------------------------------------------
def confidence_weighted_vote(
    norm_answers: Sequence[str],
    raw_answers: Sequence[str],
    ans_lps: Sequence[float],
) -> Dict[str, Any]:
    """Aggregate executed answers via confidence-weighted voting (zero extra API cost)."""
    assert len(norm_answers) == len(raw_answers) == len(ans_lps) and len(norm_answers) >= 1
    weights: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    rep_raw: Dict[str, str] = {}
    best_lp_for_ans: Dict[str, float] = {}

    for na, ra, lp in zip(norm_answers, raw_answers, ans_lps):
        key = na if na else "__EMPTY__"
        w = math.exp(max(float(lp), -5.0))
        weights[key] = weights.get(key, 0.0) + w
        counts[key] = counts.get(key, 0) + 1
        if key not in best_lp_for_ans or lp > best_lp_for_ans[key]:
            best_lp_for_ans[key] = lp
            rep_raw[key] = ra

    total_w = sum(weights.values())
    ranked = sorted(weights.items(), key=lambda kv: (-kv[1], -counts[kv[0]], kv[0]))
    top_key, top_w = ranked[0]
    second_w = ranked[1][1] if len(ranked) > 1 else 0.0

    t = len(norm_answers)
    max_count = max(counts.values())
    agreement_ratio = float(max_count) / float(t)
    is_unanimous = 1.0 if len(counts) == 1 else 0.0
    conf_vote_margin = float((top_w - second_w) / max(total_w, 1e-8))
    num_unique_norm = float(len(counts)) / float(t)

    return {
        "pred_norm": "" if top_key == "__EMPTY__" else top_key,
        "pred_raw": rep_raw[top_key],
        "agreement_ratio": agreement_ratio,
        "is_unanimous": is_unanimous,
        "conf_vote_margin": conf_vote_margin,
        "num_unique_norm": num_unique_norm,
        "num_unique": len(counts),
    }


STATE_FEATURE_DIM = 20


def build_online_state_features(
    step_t: int,
    node_stats: Sequence[Dict[str, float]],
    norm_answers: Sequence[str],
    raw_answers: Sequence[str],
    resp_embs_unit: Sequence[torch.Tensor],
    task_emb_unit: torch.Tensor,
    cum_tokens: int,
    c_ref: float,
    lam: float,
    max_nodes: int = 5,
    use_logprobs: bool = True,
    use_orthocov: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build compact, high-SNR 20-dim online execution state vector + vote summary."""
    assert len(node_stats) == step_t and step_t >= 1
    ans_lps = [s["ans_lp"] if use_logprobs else 0.0 for s in node_stats]
    vote = confidence_weighted_vote(norm_answers, raw_answers, ans_lps)

    latest = node_stats[-1]
    mean_ans_lp = float(np.mean([s["ans_lp"] for s in node_stats]))
    min_ans_margin = float(np.min([s["ans_margin"] for s in node_stats]))
    mean_ans_ent = float(np.mean([s["ans_entropy"] for s in node_stats]))
    max_ans_ent = float(np.max([s["ans_entropy"] for s in node_stats]))

    if not use_logprobs:
        latest_ans_lp = 0.0
        latest_ans_ent = 0.0
        latest_ans_margin = 0.0
        latest_mean_lp = 0.0
        latest_p05_lp = 0.0
        mean_ans_lp = 0.0
        min_ans_margin = 0.0
        mean_ans_ent = 0.0
        max_ans_ent = 0.0
    else:
        latest_ans_lp = latest["ans_lp"]
        latest_ans_ent = latest["ans_entropy"]
        latest_ans_margin = latest["ans_margin"]
        latest_mean_lp = latest["mean_lp"]
        latest_p05_lp = latest["p05_lp"]

    delta_exec = compute_exec_orthocov_residual(resp_embs_unit) if use_orthocov else 0.0
    task_resp_sim = float(torch.dot(resp_embs_unit[-1].float(), task_emb_unit.float()).item()) if use_orthocov else 0.0
    latest_agrees_solo = 1.0 if (step_t >= 2 and norm_answers[-1] == norm_answers[0]) else 0.0

    feats = np.array(
        [
            float(step_t) / float(max_nodes),
            1.0 if step_t == 1 else 0.0,
            1.0 if step_t == 2 else 0.0,
            latest_ans_lp,
            latest_ans_ent,
            latest_ans_margin,
            latest_mean_lp,
            latest_p05_lp,
            mean_ans_lp,
            min_ans_margin,
            mean_ans_ent,
            max_ans_ent,
            latest["len_norm"],
            vote["agreement_ratio"],
            vote["is_unanimous"],
            vote["conf_vote_margin"],
            vote["num_unique_norm"],
            latest_agrees_solo,
            delta_exec,
            task_resp_sim,
        ],
        dtype=np.float32,
    )
    assert feats.shape == (STATE_FEATURE_DIM,)
    # Append cost context separately in model input or keep fixed dim=22:
    cost_feats = np.array([float(cum_tokens) / float(max(c_ref, 1.0)), float(lam)], dtype=np.float32)
    full_feats = np.concatenate([feats, cost_feats], axis=0)  # [22]
    return full_feats, vote


# ---------------------------------------------------------------------------
# 4. Offline Bellman Backup over Online Execution Trajectories
# ---------------------------------------------------------------------------
@dataclass
class OnlineStepRecord:
    """Offline execution record at step t (1..max_nodes) for one task."""

    step_t: int
    features: np.ndarray  # [22]
    is_unanimous: bool
    stop_score: float
    stop_tokens: int
    verify_score: Optional[float]  # Available when t >= 2 and not unanimous
    verify_tokens: Optional[int]


def compute_online_bellman_targets(
    steps: Sequence[OnlineStepRecord],
    lam: float,
    c_ref: float,
    allow_verify: bool = True,
) -> Dict[int, Dict[int, float]]:
    """Exact backward DP computing Q*_lam(s_t, a) for every step t = 1..max_nodes.

    Returns: {step_t: {action_id: Q_star_value}}
    """
    max_t = len(steps)
    v_star: Dict[int, float] = {}
    q_star: Dict[int, Dict[int, float]] = {}

    for t in range(max_t, 0, -1):
        rec = steps[t - 1]
        assert rec.step_t == t
        u_stop = rec.stop_score - lam * float(rec.stop_tokens) / float(c_ref)
        q_map: Dict[int, float] = {ACTION_STOP: u_stop}

        if t < max_t:
            q_map[ACTION_PARALLEL] = v_star[t + 1]

        if allow_verify and t >= 2 and (not rec.is_unanimous) and rec.verify_score is not None and rec.verify_tokens is not None:
            u_ver = rec.verify_score - lam * float(rec.verify_tokens) / float(c_ref)
            q_map[ACTION_VERIFY] = u_ver

        q_star[t] = q_map
        v_star[t] = max(q_map.values())

    return q_star


# ---------------------------------------------------------------------------
# 5. Regularized Residual Q-Policy Network & Offline Simulator
# ---------------------------------------------------------------------------
class ExecMUQPolicy(nn.Module):
    """Compact regularized Q-value network predicting Q(s_t, a; lam) for a in {STOP, PARALLEL, VERIFY}."""

    def __init__(self, in_dim: int = STATE_FEATURE_DIM + 2, hidden: int = 64, dropout: float = 0.15):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.in_norm(x))


def simulate_policy_on_task(
    model: ExecMUQPolicy,
    steps: Sequence[OnlineStepRecord],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    lam: float,
    c_ref: float,
    allow_verify: bool = True,
) -> Dict[str, Any]:
    """Roll out greedy policy on a task's pre-executed online trajectory (exact parity with live inference)."""
    model.eval()
    max_t = len(steps)
    for t in range(1, max_t + 1):
        rec = steps[t - 1]
        x = (rec.features - feat_mean) / feat_std
        with torch.no_grad():
            q = model(torch.from_numpy(x).float().unsqueeze(0)).squeeze(0).numpy()

        valid = [ACTION_STOP]
        if t < max_t:
            valid.append(ACTION_PARALLEL)
        if allow_verify and t >= 2 and (not rec.is_unanimous) and rec.verify_score is not None:
            valid.append(ACTION_VERIFY)

        best_a = max(valid, key=lambda a: float(q[a]))
        if best_a == ACTION_STOP:
            return {
                "stop_step": t,
                "terminal_action": "STOP",
                "num_nodes": t,
                "used_verify": False,
                "score": rec.stop_score,
                "tokens": rec.stop_tokens,
                "utility": rec.stop_score - lam * float(rec.stop_tokens) / float(c_ref),
            }
        if best_a == ACTION_VERIFY:
            assert rec.verify_score is not None and rec.verify_tokens is not None
            return {
                "stop_step": t,
                "terminal_action": "EXPAND_VERIFY",
                "num_nodes": t + 1,
                "used_verify": True,
                "score": rec.verify_score,
                "tokens": rec.verify_tokens,
                "utility": rec.verify_score - lam * float(rec.verify_tokens) / float(c_ref),
            }
    # Fallback at max_t
    last = steps[-1]
    return {
        "stop_step": max_t,
        "terminal_action": "STOP",
        "num_nodes": max_t,
        "used_verify": False,
        "score": last.stop_score,
        "tokens": last.stop_tokens,
        "utility": last.stop_score - lam * float(last.stop_tokens) / float(c_ref),
    }


def train_exec_mu_policy(
    train_tasks_by_lam: Dict[float, List[List[OnlineStepRecord]]],
    val_tasks_eval: List[List[OnlineStepRecord]],
    c_ref: float,
    lam_eval: float = 0.05,
    allow_verify: bool = True,
    epochs: int = 120,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
    seed: int = 42,
) -> Tuple[ExecMUQPolicy, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Train ExecMUQPolicy on multi-lambda Bellman Q* targets with Huber + advantage margin loss."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Collect all (feature, q_target, valid_mask) tuples across train tasks & lambdas
    xs: List[np.ndarray] = []
    qs: List[np.ndarray] = []
    masks: List[np.ndarray] = []

    for lam, task_list in train_tasks_by_lam.items():
        for steps in task_list:
            q_star = compute_online_bellman_targets(steps, lam=lam, c_ref=c_ref, allow_verify=allow_verify)
            for rec in steps:
                qm = q_star[rec.step_t]
                q_arr = np.zeros(3, dtype=np.float32)
                m_arr = np.zeros(3, dtype=np.float32)
                for a, val in qm.items():
                    q_arr[a] = float(val)
                    m_arr[a] = 1.0
                xs.append(rec.features)
                qs.append(q_arr)
                masks.append(m_arr)

    X = np.stack(xs, axis=0)
    Q = np.stack(qs, axis=0)
    M = np.stack(masks, axis=0)

    feat_mean = X.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(X.std(axis=0), 1e-3).astype(np.float32)
    X_norm = (X - feat_mean) / feat_std

    X_t = torch.from_numpy(X_norm).float()
    Q_t = torch.from_numpy(Q).float()
    M_t = torch.from_numpy(M).float()

    model = ExecMUQPolicy(in_dim=X.shape[1], hidden=64, dropout=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = copy.deepcopy(model.state_dict())
    best_val_u = -1e9
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pred = model(X_t)
        # 1. Masked Huber regression to exact Bellman Q*
        huber = F.smooth_l1_loss(pred, Q_t, reduction="none", beta=0.05) * M_t
        reg_loss = huber.sum() / M_t.sum().clamp(min=1.0)

        # 2. Masked listwise Softmax-CE weighted by Q* / tau (sharpens argmax ranking)
        masked_q = Q_t.masked_fill(M_t < 0.5, -1e9)
        masked_pred = pred.masked_fill(M_t < 0.5, -1e9)
        target_p = F.softmax(masked_q / 0.05, dim=-1)
        log_pred_p = F.log_softmax(masked_pred / 0.1, dim=-1)
        rank_loss = -(target_p * log_pred_p).sum(dim=-1).mean()

        loss = reg_loss + 0.25 * rank_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if ep % 5 == 0 or ep == epochs:
            val_us = [
                simulate_policy_on_task(model, st, feat_mean, feat_std, lam=lam_eval, c_ref=c_ref, allow_verify=allow_verify)["utility"]
                for st in val_tasks_eval
            ]
            mean_vu = float(np.mean(val_us))
            if mean_vu > best_val_u + 1e-6:
                best_val_u = mean_vu
                best_state = copy.deepcopy(model.state_dict())
                best_ep = ep

    model.load_state_dict(best_state)
    model.eval()
    return model, feat_mean, feat_std, {"best_val_u": round(best_val_u, 5), "best_epoch": best_ep, "n_samples": len(xs)}

