"""Single-pass Frontier-Leaf DAG Executor with N=1 Solo Bypass."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

from prefix_mu_arg.canonical import Trajectory, dag_topological_coords


def select_frontier_leaves(n: int, edges: Sequence[Tuple[int, int]]) -> List[int]:
    """Return node indices with out_deg == 0 (frontier leaves zeta_u^{(N)} == 1)."""
    if n == 0:
        return []
    _, _, _, frontier = dag_topological_coords(n, edges)
    return [u for u, is_leaf in enumerate(frontier) if is_leaf == 1]


class FrontierDAGExecutor:
    """Clean single-pass topological DAG executor with N=1 Solo Bypass and frontier-leaf aggregation.

    For N == 1: executes worker 0 directly and returns its output (decision_node is NOT invoked).
    For N >= 2: executes workers 0..N-1 in a single topological pass, then feeds ONLY terminal
    frontier leaves (out_deg == 0) into decision_fn.
    """

    def __init__(
        self,
        worker_fn: Callable[[int, int, str, Dict[int, str]], str],
        decision_fn: Callable[[str, Dict[int, str]], str],
    ):
        """
        Args:
            worker_fn(node_idx, role_id, task_text, pred_outputs) -> output_str
            decision_fn(task_text, frontier_outputs) -> final_answer_str
        """
        self.worker_fn = worker_fn
        self.decision_fn = decision_fn

    def run(self, traj: Trajectory, task_text: str) -> Tuple[str, Dict[str, Any]]:
        """Execute ordered trajectory in a single pass and return (final_answer, trace)."""
        n = traj.num_nodes
        if n == 0:
            raise ValueError("Cannot execute empty trajectory (N == 0).")

        edges = traj.to_edges()
        preds: List[List[int]] = [[] for _ in range(n)]
        for u, v in edges:
            preds[v].append(u)

        outputs: Dict[int, str] = {}
        for idx, role_id in enumerate(traj.roles):
            pred_outs = {u: outputs[u] for u in preds[idx]}
            outputs[idx] = self.worker_fn(idx, role_id, task_text, pred_outs)

        if n == 1:
            return outputs[0], {
                "solo_bypass": True,
                "frontier_leaves": [0],
                "decision_inputs": {},
                "worker_outputs": outputs,
            }

        leaves = select_frontier_leaves(n, edges)
        frontier_outputs = {u: outputs[u] for u in leaves}
        final_ans = self.decision_fn(task_text, frontier_outputs)
        return final_ans, {
            "solo_bypass": False,
            "frontier_leaves": leaves,
            "decision_inputs": frontier_outputs,
            "worker_outputs": outputs,
        }


def connect_frontier_leaves_only(test_graph: Any) -> List[str]:
    """Wire ONLY terminal frontier leaves (len(spatial_successors) == 0) to test_graph.decision_node."""
    leaf_ids: List[str] = []
    for node_id, node in test_graph.nodes.items():
        if len(node.spatial_successors) == 0:
            node.add_successor(test_graph.decision_node, "spatial")
            leaf_ids.append(node_id)
    return leaf_ids
