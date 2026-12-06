"""Offline Prefix-Continuation Tree, Bottom-Up Bellman Backup, and Candidate-Restricted Listwise Loss."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from prefix_mu_arg.canonical import (
    CanonicalGraphKey,
    Trajectory,
    TrajectoryKey,
    trajectory_to_edges,
)
from prefix_mu_arg.model import PrefixMUARGModel

# Step action: ("STOP", -1) or (role_id, mask_int). At t=0, mask_int == 0.
StepAction = Tuple[int, int]
STOP_ACTION: StepAction = (-1, -1)


class NodeStatus(str, Enum):
    MAX_NODES = "MAX_NODES"
    BUDGET_UNEXPANDED = "BUDGET_UNEXPANDED"
    EXPANDED = "EXPANDED"


@dataclass
class PrefixNode:
    """A node in the offline prefix tree, strictly indexed by ordered trajectory_key."""

    trajectory_key: TrajectoryKey
    canonical_graph_key: Optional[CanonicalGraphKey]  # None only for empty root ()
    status: NodeStatus
    score: Optional[float] = None  # None for empty root ()
    cost: Optional[float] = None  # Normalized token cost; None for empty root ()
    children: Dict[StepAction, TrajectoryKey] = field(default_factory=dict)


@dataclass
class BellmanResult:
    """Outputs of bottom-up Bellman backup on a PrefixTree for a given lambda."""

    v_star: Dict[TrajectoryKey, float]
    q_star: Dict[TrajectoryKey, Dict[StepAction, float]]
    # For each (prefix_key, action), exact complete terminal trajectory_key achieving q_star
    best_terminal_traj: Dict[TrajectoryKey, Dict[StepAction, TrajectoryKey]]


class PrefixTree:
    """Shared-prefix cache separating ordered trajectory_key from canonical_graph_key."""

    def __init__(self, task_id: str, max_nodes: int = 5):
        self.task_id = task_id
        self.max_nodes = max_nodes
        self.nodes: Dict[TrajectoryKey, PrefixNode] = {
            (): PrefixNode(trajectory_key=(), canonical_graph_key=None, status=NodeStatus.EXPANDED)
        }
        # Execution result cache keyed by isomorphism-invariant canonical_graph_key
        self.exec_cache: Dict[CanonicalGraphKey, Tuple[float, float]] = {}

    def add_prefix(
        self,
        parent_key: TrajectoryKey,
        action: StepAction,
        score: float,
        cost: float,
        status: NodeStatus = NodeStatus.BUDGET_UNEXPANDED,
    ) -> TrajectoryKey:
        """Add child prefix parent_key + (action,) preserving exact ordered parent-child link."""
        if parent_key not in self.nodes:
            raise KeyError(f"Parent prefix {parent_key} not found in PrefixTree.")
        role_id, mask_int = action
        if len(parent_key) == 0 and mask_int != 0:
            raise ValueError("Root expansion at t=0 must have mask_int == 0.")

        child_key: TrajectoryKey = parent_key + ((role_id, mask_int),)
        c_key = Trajectory(child_key).canonical_graph_key()

        # Deduplicate execution cache by canonical_graph_key while preserving ordered trajectory_key!
        if c_key not in self.exec_cache:
            self.exec_cache[c_key] = (float(score), float(cost))
        cached_score, cached_cost = self.exec_cache[c_key]

        if child_key not in self.nodes:
            eff_status = NodeStatus.MAX_NODES if len(child_key) >= self.max_nodes else status
            self.nodes[child_key] = PrefixNode(
                trajectory_key=child_key,
                canonical_graph_key=c_key,
                status=eff_status,
                score=cached_score,
                cost=cached_cost,
            )
        parent = self.nodes[parent_key]
        parent.children[action] = child_key
        parent.status = NodeStatus.EXPANDED
        return child_key

    def trainable_prefixes(self) -> List[TrajectoryKey]:
        """Return empty root (if it has children) plus all non-empty EXPANDED prefixes."""
        out: List[TrajectoryKey] = []
        for k, node in self.nodes.items():
            if len(k) == 0:
                if len(node.children) > 0:
                    out.append(k)
            elif node.status == NodeStatus.EXPANDED and len(node.children) > 0:
                out.append(k)
        return out


def bellman_backup(tree: PrefixTree, lam: float) -> BellmanResult:
    """Exact bottom-up finite-horizon Bellman backup preserving winning terminal trajectories."""
    v_star: Dict[TrajectoryKey, float] = {}
    q_star: Dict[TrajectoryKey, Dict[StepAction, float]] = {}
    best_terminal_traj: Dict[TrajectoryKey, Dict[StepAction, TrajectoryKey]] = {}

    # Sort all nodes by depth descending (leaves -> root)
    sorted_keys = sorted(tree.nodes.keys(), key=len, reverse=True)

    for key in sorted_keys:
        node = tree.nodes[key]
        if len(key) == 0:
            # Empty root t=0: ONLY role actions, NO STOP
            q_map: Dict[StepAction, float] = {}
            term_map: Dict[StepAction, TrajectoryKey] = {}
            best_v = -float("inf")
            for act, child_key in node.children.items():
                val = v_star[child_key]
                q_map[act] = val
                # Best terminal trajectory of child_key
                c_best_act = max(q_star[child_key].items(), key=lambda kv: kv[1])[0]
                term_map[act] = best_terminal_traj[child_key][c_best_act]
                if val > best_v:
                    best_v = val
            q_star[key] = q_map
            best_terminal_traj[key] = term_map
            v_star[key] = best_v if node.children else 0.0
            continue

        assert node.score is not None and node.cost is not None
        v_stop = node.score - lam * node.cost
        q_map = {STOP_ACTION: v_stop}
        term_map = {STOP_ACTION: key}
        best_v = v_stop

        if node.status == NodeStatus.EXPANDED and len(node.children) > 0:
            for act, child_key in node.children.items():
                val = v_star[child_key]
                q_map[act] = val
                c_best_act = max(q_star[child_key].items(), key=lambda kv: kv[1])[0]
                term_map[act] = best_terminal_traj[child_key][c_best_act]
                if val > best_v:
                    best_v = val

        v_star[key] = best_v
        q_star[key] = q_map
        best_terminal_traj[key] = term_map

    return BellmanResult(v_star=v_star, q_star=q_star, best_terminal_traj=best_terminal_traj)


def prefix_listwise_loss(
    model: PrefixMUARGModel,
    ref_model: PrefixMUARGModel,
    h_tok: torch.Tensor,
    m_x: torch.Tensor,
    raw_role_embs: torch.Tensor,
    tree: PrefixTree,
    lam: float,
    tau_temp: float = 0.1,
    beta_kl: float = 0.05,
    candidate_restricted: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Prefix-MU-ARG loss: candidate-restricted Listwise CE + full-space chain-rule KL."""
    b_res = bellman_backup(tree, lam)
    prefixes = tree.trainable_prefixes()
    if not prefixes:
        zero = torch.tensor(0.0, device=h_tok.device, dtype=h_tok.dtype, requires_grad=True)
        return zero, {"ce": 0.0, "kl": 0.0, "num_prefixes": 0}

    z_tok, z_0 = model.encode_task(h_tok, m_x)
    all_role_embs = model.encode_roles(raw_role_embs)
    c_lam = model.encode_lambda(lam, z_tok.device, z_tok.dtype)
    R = all_role_embs.shape[0]
    eps = 1e-12

    with torch.no_grad():
        ref_z_tok, ref_z_0 = ref_model.encode_task(h_tok, m_x)
        ref_role_embs = ref_model.encode_roles(raw_role_embs)
        ref_c_lam = ref_model.encode_lambda(lam, ref_z_tok.device, ref_z_tok.dtype)

    total_ce = torch.tensor(0.0, device=z_tok.device, dtype=z_tok.dtype)
    total_kl = torch.tensor(0.0, device=z_tok.device, dtype=z_tok.dtype)

    for key in prefixes:
        t = len(key)
        prefix_roles = [r for r, _ in key]
        prefix_edges = trajectory_to_edges(key)

        node_p, mask_p = model.step_distributions(
            z_tok, m_x, z_0, all_role_embs, prefix_roles, prefix_edges, c_lam
        )
        with torch.no_grad():
            ref_node_p, ref_mask_p = ref_model.step_distributions(
                ref_z_tok, m_x, ref_z_0, ref_role_embs, prefix_roles, prefix_edges, ref_c_lam
            )

        q_map = b_res.q_star[key]
        actions = list(q_map.keys())
        q_vals = torch.tensor([q_map[a] for a in actions], device=z_tok.device, dtype=z_tok.dtype)
        weights = F.softmax(q_vals / tau_temp, dim=0)

        act_probs: List[torch.Tensor] = []
        for a in actions:
            if a == STOP_ACTION:
                act_probs.append(node_p[R])
            elif t == 0:
                act_probs.append(node_p[a[0]])
            else:
                assert mask_p is not None
                act_probs.append(node_p[a[0]] * mask_p[a[0], a[1]])

        p_vec = torch.stack(act_probs).clamp(min=eps)
        if candidate_restricted:
            p_cond = p_vec / p_vec.sum().clamp(min=eps)
            ce = -(weights * torch.log(p_cond.clamp(min=eps))).sum()
        else:
            ce = -(weights * torch.log(p_vec)).sum()

        kl = PrefixMUARGModel.step_joint_kl(node_p, mask_p, ref_node_p, ref_mask_p)
        total_ce = total_ce + ce
        total_kl = total_kl + kl

    n_p = float(len(prefixes))
    mean_ce = total_ce / n_p
    mean_kl = total_kl / n_p
    loss = mean_ce + beta_kl * mean_kl
    return loss, {"ce": float(mean_ce.item()), "kl": float(mean_kl.item()), "num_prefixes": len(prefixes)}
