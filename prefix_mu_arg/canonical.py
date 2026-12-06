"""Canonical DAG representation, ordered trajectory keys, topological coordinates, and TaskId-grouped splits."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

# Ordered trajectory key: tuple of (role_id, incoming_edge_mask_int) for t = 0..N-1 (mask_0 == 0).
TrajectoryKey = Tuple[Tuple[int, int], ...]
# Isomorphism-invariant canonical graph key: (canonical_role_ids_tuple, upper_tri_bits_int).
CanonicalGraphKey = Tuple[Tuple[int, ...], int]


def mask_int_to_list(mask_int: int, t: int) -> List[int]:
    """Decode bitmask integer into length-t binary list [m_0, ..., m_{t-1}]."""
    return [(mask_int >> u) & 1 for u in range(t)]


def mask_list_to_int(mask_bits: Sequence[int]) -> int:
    """Encode length-t binary sequence [m_0, ..., m_{t-1}] into bitmask integer."""
    val = 0
    for u, b in enumerate(mask_bits):
        if int(b) != 0:
            val |= 1 << u
    return val


@dataclass(frozen=True)
class Trajectory:
    """Ordered construction trajectory tau = ((r_0, 0), (r_1, m_1), ..., (r_{N-1}, m_{N-1}))."""

    steps: TrajectoryKey

    @property
    def num_nodes(self) -> int:
        return len(self.steps)

    @property
    def roles(self) -> Tuple[int, ...]:
        return tuple(r for r, _ in self.steps)

    @property
    def masks(self) -> Tuple[int, ...]:
        return tuple(m for _, m in self.steps)

    def to_edges(self) -> List[Tuple[int, int]]:
        return trajectory_to_edges(self.steps)

    def canonical_graph_key(self) -> CanonicalGraphKey:
        c_roles, c_bits, _ = canonicalize_dag(self.roles, self.to_edges())
        return (c_roles, c_bits)


def trajectory_to_edges(steps: TrajectoryKey) -> List[Tuple[int, int]]:
    """Convert ordered trajectory steps into directed edge list (u, t) with u < t."""
    edges: List[Tuple[int, int]] = []
    for t, (_, mask_int) in enumerate(steps):
        if t == 0:
            continue
        for u in range(t):
            if (mask_int >> u) & 1:
                edges.append((u, t))
    return edges


def _is_valid_topo_perm(perm: Tuple[int, ...], edges: Sequence[Tuple[int, int]]) -> bool:
    pos = {node: idx for idx, node in enumerate(perm)}
    for u, v in edges:
        if pos[u] >= pos[v]:
            return False
    return True


def canonicalize_dag(
    roles: Sequence[int],
    edges: Sequence[Tuple[int, int]],
) -> Tuple[Tuple[int, ...], int, Tuple[int, ...]]:
    """Return exact isomorphism-invariant lexicographically minimal topological signature.

    Enumerates all valid topological orderings (for N <= 5, at most 5! = 120 permutations)
    and selects the ordering minimizing (role_ids_tuple, upper_tri_bits_int).
    """
    n = len(roles)
    if n == 0:
        return (), 0, ()
    if n > 7:
        raise ValueError(f"Exact canonicalization is intended for small DAGs (N <= 7), got N={n}")

    edge_set = set((int(u), int(v)) for u, v in edges)
    best_sig: Tuple[Tuple[int, ...], int] | None = None
    best_perm: Tuple[int, ...] = tuple(range(n))

    for perm in itertools.permutations(range(n)):
        if not _is_valid_topo_perm(perm, edge_set):
            continue
        perm_roles = tuple(int(roles[node]) for node in perm)
        # Upper-triangular bit encoding in fixed order: for v=1..n-1, for u=0..v-1
        bits = 0
        bit_idx = 0
        for v_pos in range(1, n):
            v_orig = perm[v_pos]
            for u_pos in range(v_pos):
                u_orig = perm[u_pos]
                if (u_orig, v_orig) in edge_set:
                    bits |= 1 << bit_idx
                bit_idx += 1
        sig = (perm_roles, bits)
        if best_sig is None or sig < best_sig:
            best_sig = sig
            best_perm = perm

    if best_sig is None:
        raise ValueError("Input graph contains a cycle and is not a valid DAG.")
    return best_sig[0], best_sig[1], best_perm


def dag_topological_coords(
    n: int,
    edges: Sequence[Tuple[int, int]],
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Compute (in_deg, out_deg, longest_depth, frontier_indicator) for a DAG with edges u < v."""
    in_deg = [0] * n
    out_deg = [0] * n
    preds: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        if not (0 <= u < v < n):
            raise ValueError(f"Expected strictly upper-triangular DAG edge 0 <= u < v < {n}, got ({u}, {v})")
        in_deg[v] += 1
        out_deg[u] += 1
        preds[v].append(u)

    depth = [0] * n
    for v in range(n):
        if preds[v]:
            depth[v] = 1 + max(depth[u] for u in preds[v])
    frontier = [1 if out_deg[u] == 0 else 0 for u in range(n)]
    return in_deg, out_deg, depth, frontier


def group_split_by_task_id(
    items: Sequence[Dict[str, Any]],
    val_ratio: float = 0.2,
    seed: int = 42,
    task_id_key: str = "task_id",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split items into (train, val) strictly grouped by TaskId so no task leaks across splits."""
    unique_ids = sorted({item[task_id_key] for item in items})
    rng = random.Random(seed)
    rng.shuffle(unique_ids)
    n_val = max(1, int(round(len(unique_ids) * val_ratio))) if len(unique_ids) > 1 else 0
    val_ids = set(unique_ids[:n_val])
    train_items = [it for it in items if it[task_id_key] not in val_ids]
    val_items = [it for it in items if it[task_id_key] in val_ids]
    return train_items, val_items
