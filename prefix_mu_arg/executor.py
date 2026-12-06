"""Single-pass Frontier-Leaf DAG Executor with N=1 Solo Bypass."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

from prefix_mu_arg.canonical import Trajectory, canonicalize_dag, dag_topological_coords


def _canonical_edges_from_bits(n: int, bits: int) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []
    bit_idx = 0
    for v in range(1, n):
        for u in range(v):
            if (bits >> bit_idx) & 1:
                edges.append((u, v))
            bit_idx += 1
    return edges


def select_frontier_leaves(n: int, edges: Sequence[Tuple[int, int]]) -> List[int]:
    """Return node indices with out_deg == 0 (frontier leaves zeta_u^{(N)} == 1)."""
    if n == 0:
        return []
    _, _, _, frontier = dag_topological_coords(n, edges)
    return [u for u, is_leaf in enumerate(frontier) if is_leaf == 1]


class FrontierDAGExecutor:
    """Canonical-order single-pass topological DAG executor with N=1 Solo Bypass.

    Every trajectory is first canonicalized to its unique isomorphism-invariant (c_roles, c_edges)
    before invoking worker_fn and decision_fn, guaranteeing identical prompts and cache consistency
    across isomorphic trajectories (e.g., [B, A] vs [A, B]).
    """

    def __init__(
        self,
        worker_fn: Callable[[int, int, str, Dict[int, str]], str],
        decision_fn: Callable[[str, Dict[int, str]], str],
    ):
        self.worker_fn = worker_fn
        self.decision_fn = decision_fn

    def run(self, traj: Trajectory, task_text: str) -> Tuple[str, Dict[str, Any]]:
        """Execute trajectory in canonical topological order and return (final_answer, trace)."""
        n = traj.num_nodes
        if n == 0:
            raise ValueError("Cannot execute empty trajectory (N == 0).")

        c_roles, c_bits, _ = canonicalize_dag(traj.roles, traj.to_edges())
        c_edges = _canonical_edges_from_bits(n, c_bits)
        preds: List[List[int]] = [[] for _ in range(n)]
        for u, v in c_edges:
            preds[v].append(u)

        outputs: Dict[int, str] = {}
        for idx, role_id in enumerate(c_roles):
            pred_outs = {u: outputs[u] for u in preds[idx]}
            outputs[idx] = self.worker_fn(idx, role_id, task_text, pred_outs)

        if n == 1:
            return outputs[0], {
                "solo_bypass": True,
                "canonical_graph_key": (c_roles, c_bits),
                "frontier_leaves": [0],
                "decision_inputs": {},
                "worker_outputs": outputs,
            }

        leaves = select_frontier_leaves(n, c_edges)
        frontier_outputs = {u: outputs[u] for u in leaves}
        final_ans = self.decision_fn(task_text, frontier_outputs)
        return final_ans, {
            "solo_bypass": False,
            "canonical_graph_key": (c_roles, c_bits),
            "frontier_leaves": leaves,
            "decision_inputs": frontier_outputs,
            "worker_outputs": outputs,
        }
