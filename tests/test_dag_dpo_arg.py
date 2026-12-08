"""Zero-API unit tests for Module 1 (F-DAGNN + OrthoCov) and Module 2 (Cost-Aware Graph-DPO)."""

from __future__ import annotations

import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import networkx as nx
import numpy as np
import torch

from experiment.model import ARGDesigner
from experiment.train_dag_dpo import GraphCandidate, build_preference_pairs, train_dag_dpo


def _make_dummy_args(tmp_path: Path, use_struct_dec: bool) -> Tuple[SimpleNamespace, dict, dict]:
    roles = ["RoleA", "RoleB", "RoleC", "RoleD"]
    rng = np.random.RandomState(42)
    embs = {r: torch.tensor(rng.randn(384).astype(np.float32)) for r in roles}
    emb_path = tmp_path / "precomputed_role_embeddings.pkl"
    with open(emb_path, "wb") as f:
        pickle.dump(embs, f)

    role_mapping = {r: i for i, r in enumerate(roles)}
    id_to_role = {i: r for i, r in enumerate(roles)}
    args = SimpleNamespace(
        data_dir=str(tmp_path),
        dataset="dummy",
        role_mapping=role_mapping,
        id_to_role=id_to_role,
        START_TOKEN_ID=len(roles),
        END_TOKEN_ID=len(roles) + 1,
        max_prev_node=4,
        max_head_and_tail=None,
        is_dag=True,
        embedding_dim=384,
        embedding_size_node_level_transformer=64,
        hidden_size_node_level_transformer=64,
        embedding_size_edge_level_transformer=32,
        hidden_size_edge_level_transformer=32,
        embedding_size_node_output=64,
        device="cpu",
        debug=False,
        use_struct_dec=use_struct_dec,
        struct_d_model=64,
    )
    data_stats = {
        "max_num_nodes": 5,
        "min_num_nodes": 1,
        "num_node_labels": len(roles) + 2,
        "num_edge_labels": 1,
        "agent_nums": 4,
    }
    return args, data_stats, embs


def _make_graph(role_names, edges, embs):
    G = nx.DiGraph()
    for i, r in enumerate(role_names):
        G.add_node(i, role=r, role_embedding=embs[r].numpy())
    for u, v in edges:
        G.add_edge(u, v, label=1)
    return G


def test_module1_forward_sample_and_gradients(tmp_path: Path):
    """Module 1 (F-DAGNN + OrthoCov) runs forward & sample cleanly and propagates gradients."""
    for use_struct_dec in (False, True):
        args, stats, embs = _make_dummy_args(tmp_path, use_struct_dec=use_struct_dec)
        model = ARGDesigner(args, dict(stats))

        g1 = _make_graph(["RoleA", "RoleB", "RoleC"], [(0, 1), (1, 2), (0, 2)], embs)
        g2 = _make_graph(["RoleB", "RoleD"], [(0, 1)], embs)
        task_emb = torch.randn(2, 384)

        log_ll, role_acc = model([g1, g2], task_emb)
        assert log_ll.shape == (2,)
        assert torch.isfinite(log_ll).all()
        assert 0.0 <= role_acc <= 100.0

        loss = -log_ll.mean()
        loss.backward()

        if use_struct_dec:
            # Verify Module 1 parameters received real non-zero gradients
            gnn_grad_norm = sum(
                p.grad.abs().sum().item() for p in model.struct_gnn.parameters() if p.grad is not None
            )
            proj_grad_norm = model.struct_out_proj[0].weight.grad.abs().sum().item()
            assert gnn_grad_norm > 0.0, "FDAGNNEncoder received zero gradient!"
            assert proj_grad_norm > 0.0, "struct_out_proj received zero gradient!"

        # Verify sample() works cleanly (ARGDesigner.sample expects 1D task_embedding [384])
        model.eval()
        with torch.no_grad():
            sampled = model.sample(num_samples=2, batch_size=1, task_embedding=task_emb[0])
        assert len(sampled) == 2
        for g in sampled:
            assert 1 <= g.number_of_nodes() <= 5
            assert nx.is_directed_acyclic_graph(g)


def test_module2_preference_pairs_and_four_ablations(tmp_path: Path):
    """Module 2 builds correctness & parsimony pairs and increases DPO preference margin."""
    args, stats, embs = _make_dummy_args(tmp_path, use_struct_dec=True)

    # Compact good graph vs bloated/wrong graphs on 6 synthetic tasks
    g_compact = _make_graph(["RoleA", "RoleB"], [(0, 1)], embs)
    g_bloated = _make_graph(["RoleA", "RoleB", "RoleC", "RoleD"], [(0, 1), (1, 2), (2, 3)], embs)
    g_wrong = _make_graph(["RoleC", "RoleD", "RoleC"], [(0, 1), (1, 2)], embs)

    cands_by_task = {}
    for i in range(6):
        t_emb = torch.randn(384)
        cands_by_task[f"task_{i}"] = [
            GraphCandidate(f"task_{i}", g_compact, t_emb, score=1.0, total_tokens=500),
            GraphCandidate(f"task_{i}", g_bloated, t_emb, score=1.0, total_tokens=2000),
            GraphCandidate(f"task_{i}", g_wrong, t_emb, score=0.0, total_tokens=1500),
        ]

    pos_cands, pairs, c_ref = build_preference_pairs(cands_by_task, lam=0.05, min_margin=0.01)
    assert len(pos_cands) == 6
    assert len(pairs) == 12
    ptypes = {p.pair_type for p in pairs}
    assert ptypes == {"correctness", "parsimony"}
    assert c_ref > 0

    # Verify all 4 ablation variants train cleanly
    for use_m1, use_m2 in [(True, True), (False, True), (True, False), (False, False)]:
        a, st, _ = _make_dummy_args(tmp_path, use_struct_dec=use_m1)
        m = ARGDesigner(a, dict(st))
        res = train_dag_dpo(
            m,
            pos_cands,
            pairs,
            use_graph_dpo=use_m2,
            sft_epochs=4,
            dpo_epochs=6,
            batch_size=4,
            seed=42,
        )
        assert res["use_struct_dec"] is use_m1
        assert res["use_graph_dpo"] is use_m2
        if use_m2:
            assert "dpo_final" in res
            assert res["dpo_final"]["pair_acc"] >= 0.75, f"DPO failed to separate pos/neg: {res}"
