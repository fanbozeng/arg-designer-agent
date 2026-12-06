"""Zero-API deterministic unit tests for Prefix-MU-ARG (Frozen Spec v1.3)."""

from __future__ import annotations

import copy
import inspect
import math
import random
import unittest

import torch
import torch.nn.functional as F

from prefix_mu_arg.canonical import (
    Trajectory,
    canonicalize_dag,
)
from prefix_mu_arg.data_utils import group_split_by_task_id
from prefix_mu_arg.executor import FrontierDAGExecutor
from prefix_mu_arg.model import FDAGNNEncoder, LambdaAdaLN, OrthoCovModule, PrefixMUARGModel
from prefix_mu_arg.prefix_tree import (
    STOP_ACTION,
    NodeStatus,
    PrefixTree,
    bellman_backup,
    prefix_listwise_loss,
    warm_start_mle_loss,
)


class TestPrefixMUARG(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        random.seed(42)

    # 1. Exact isomorphism-invariant canonicalization + [B, A] trajectory vs canonical key separation
    def test_canonical_topo_order_invariance(self):
        # 3-node counterexample: two same-role roots A(r=0), B(r=0), only one connects to C(r=1)
        roles_1 = [0, 0, 1]
        edges_1 = [(0, 2)]  # A(0) -> C(2), B(1) isolated
        roles_2 = [0, 0, 1]
        edges_2 = [(1, 2)]  # B(1) -> C(2), A(0) isolated (swapped A and B)

        c_roles_1, c_bits_1, _ = canonicalize_dag(roles_1, edges_1)
        c_roles_2, c_bits_2, _ = canonicalize_dag(roles_2, edges_2)
        self.assertEqual((c_roles_1, c_bits_1), (c_roles_2, c_bits_2))

        # 20 random relabelings of a 5-node DAG with parallel roots and diamond merge
        base_roles = [2, 0, 1, 0, 3]
        base_edges = [(0, 2), (1, 2), (2, 4), (3, 4)]
        ref_roles, ref_bits, _ = canonicalize_dag(base_roles, base_edges)
        rng = random.Random(123)
        for _ in range(20):
            perm = list(range(5))
            rng.shuffle(perm)
            inv = {old: new for new, old in enumerate(perm)}
            new_roles = [base_roles[old] for old in perm]
            new_edges = [(inv[u], inv[v]) for u, v in base_edges]
            cr, cb, _ = canonicalize_dag(new_roles, new_edges)
            self.assertEqual((cr, cb), (ref_roles, ref_bits))

        # Dual-root [B, A] separation: role_id(A)=0 < role_id(B)=1
        # Collect root B=(1,0), then add parallel independent root A=(0,0)
        tree = PrefixTree("dual_root_task", max_nodes=5)
        k_b = tree.add_prefix((), (1, 0), score=0.6, cost=0.2, status=NodeStatus.EXPANDED)
        k_ba = tree.add_prefix(k_b, (0, 0), score=1.0, cost=0.4, status=NodeStatus.BUDGET_UNEXPANDED)
        # Canonical key is [0, 1], while ordered trajectory keeps root B=1!
        self.assertEqual(tree.nodes[k_ba].canonical_graph_key, ((0, 1), 0))
        res = bellman_backup(tree, lam=0.1)
        best_term = res.best_terminal_traj[()][(1, 0)]
        self.assertEqual(best_term[0][0], 1)  # First role MUST remain B (1)
        self.assertEqual(Trajectory(best_term).canonical_graph_key(), ((0, 1), 0))

    # 2. OrthoCov bounds, rank-deficiency (5x Bug Fixer), near-collinear spectral bound, cascaded delta_t
    def test_orthocov_bounds_and_rank_deficiency(self):
        d, R, eta = 256, 6, 1e-3
        oc = OrthoCovModule(d_model=d, eta=eta)
        torch.manual_seed(7)

        # Near-collinear roles test across theta in [1e-5, 1.0]
        e0 = torch.zeros(d)
        e0[0] = 1.0
        e1_ortho = torch.zeros(d)
        e1_ortho[1] = 1.0
        bound = math.sqrt(eta) / 2.0 + 1e-6

        for exp in range(-5, 1):
            theta = 10.0 ** exp
            e_near = math.cos(theta) * e0 + math.sin(theta) * e1_ortho
            prefix = torch.stack([e0, e_near], dim=0)
            res = oc.orthogonal_residual_vecs(prefix, prefix)
            norms = torch.linalg.norm(res, dim=-1)
            self.assertTrue(torch.all(norms <= bound).item(), f"Exceeded sqrt(eta)/2 at theta={theta}: {norms}")

        # 5x identical role (rank-1 matrix, 5x Bug Fixer) -> finite Cholesky + finite gradient
        raw = F.normalize(torch.randn(R, d), p=2, dim=-1).requires_grad_(True)
        dup_prefix = raw[0:1].repeat(5, 1)
        z0 = torch.randn(d)
        delta_dup = oc.compute_delta_t(z0, raw, dup_prefix)
        self.assertTrue(torch.isfinite(delta_dup).item())
        self.assertGreaterEqual(float(delta_dup.item()), 0.0)
        self.assertLessEqual(float(delta_dup.item()), 1.0 + 1e-6)
        delta_dup.backward()
        self.assertTrue(torch.isfinite(raw.grad).all().item())

        # Monotonicity when adding orthogonal roles inside full-role subspace
        ortho_roles = torch.eye(d)[:R]  # R orthonormal roles
        z_in_span = ortho_roles.sum(dim=0)
        d0 = float(oc.compute_delta_t(z_in_span, ortho_roles, torch.empty(0, d)).item())
        d1 = float(oc.compute_delta_t(z_in_span, ortho_roles, ortho_roles[:1]).item())
        d2 = float(oc.compute_delta_t(z_in_span, ortho_roles, ortho_roles[:2]).item())
        d6 = float(oc.compute_delta_t(z_in_span, ortho_roles, ortho_roles[:6]).item())
        self.assertGreaterEqual(d0, d1)
        self.assertGreaterEqual(d1, d2)
        self.assertGreaterEqual(d2, d6)
        self.assertLess(d6, 0.01)

    # 3. F-DAGNN reverse message isolation (identical structural coords, differing downstream consumer role)
    def test_fdagnn_reverse_message_isolation(self):
        d = 64
        gnn = FDAGNNEncoder(d_model=d, max_nodes=5, num_layers=2)
        gnn.eval()
        c_lam = torch.zeros(d)
        torch.manual_seed(11)
        role_bank = F.normalize(torch.randn(4, d), p=2, dim=-1)

        # Graph A: 0->2, 1->2 where node 2 is Critic (role 2)
        # Graph B: 0->2, 1->2 where node 2 is Mathematician (role 3)
        # Node 1 has IDENTICAL structural coords (in_deg=0, out_deg=1, depth=0, frontier=0) in A and B!
        embs_a = role_bank[[0, 1, 2]]
        embs_b = role_bank[[0, 1, 3]]
        edges = [(0, 2), (1, 2)]

        with torch.no_grad():
            ha_on, _, _, _ = gnn(embs_a, edges, c_lam, disable_reverse_msg=False)
            hb_on, _, _, _ = gnn(embs_b, edges, c_lam, disable_reverse_msg=False)
            diff_on = float(torch.linalg.norm(ha_on[1] - hb_on[1]).item())

            ha_off, _, _, _ = gnn(embs_a, edges, c_lam, disable_reverse_msg=True)
            hb_off, _, _, _ = gnn(embs_b, edges, c_lam, disable_reverse_msg=True)
            diff_off = float(torch.linalg.norm(ha_off[1] - hb_off[1]).item())

        self.assertGreater(diff_on, 1e-4)
        self.assertAlmostEqual(diff_off, 0.0, places=6)

    # 4. Trajectory log_prob exact match + bimodal mask fitting + candidate-restricted OOC check + joint greedy decode
    def test_bimodal_mask_and_joint_greedy_decode(self):
        torch.manual_seed(42)
        model = PrefixMUARGModel(d_input=32, d_model=64, max_nodes=5)
        model.eval()
        h_tok = torch.randn(6, 32)
        m_x = torch.ones(6)
        raw_roles = torch.randn(4, 32)

        # (4a) 50 sampled trajectories: sample() log_prob == trajectory_log_prob() within 1e-5
        gen = torch.Generator().manual_seed(99)
        for _ in range(50):
            traj, sample_lp = model.sample(h_tok, m_x, raw_roles, lam=0.05, generator=gen)
            exact_lp = float(model.trajectory_log_prob(h_tok, m_x, raw_roles, traj, lam=0.05).item())
            self.assertAlmostEqual(sample_lp, exact_lp, delta=1e-5)

        # (4b) Full-support bimodal mask fitting: 2 predecessors, 1 candidate role (R=1),
        # target over {STOP, 00, 01, 10, 11} = {0.02, 0.005, 0.485, 0.485, 0.005}
        m_bi = PrefixMUARGModel(d_input=16, d_model=32, max_nodes=5)
        opt = torch.optim.Adam(m_bi.parameters(), lr=1e-2)
        h_bi = torch.randn(4, 16)
        mx_bi = torch.ones(4)
        roles_bi = torch.randn(1, 16)
        target_joint = torch.tensor([0.02, 0.005, 0.485, 0.485, 0.005])  # [STOP, 00(0), 01(1), 10(2), 11(3)]

        for _ in range(250):
            opt.zero_grad()
            ctx = m_bi.encode_context(h_bi, mx_bi, roles_bi, 0.0)
            np_, mp_ = m_bi.step_distributions(ctx, [0, 0], [(0, 1)])
            assert mp_ is not None
            joint = torch.cat([np_[1:2], (np_[0] * mp_[0])], dim=0).clamp(min=1e-12)
            loss = -(target_joint * torch.log(joint)).sum()
            loss.backward()
            opt.step()

        m_bi.eval()
        with torch.no_grad():
            ctx = m_bi.encode_context(h_bi, mx_bi, roles_bi, 0.0)
            np_, mp_ = m_bi.step_distributions(ctx, [0, 0], [(0, 1)])
            p_m = mp_[0]
            # Mask indices: 0='00', 1='10'(bit0), 2='01'(bit1), 3='11'
            self.assertLess(abs(float(p_m[1].item()) - 0.495), 0.05)
            self.assertLess(abs(float(p_m[2].item()) - 0.495), 0.05)
            self.assertLess(float((p_m[0] + p_m[3]).item()), 0.05)
            best_m = int(torch.argmax(p_m).item())
            self.assertIn(best_m, (1, 2))

        # (4c) Genuine greedy_decode test at t=2 (2 predecessors, 2^2=4 masks):
        # STOP=0.40, (r=0, m=1)=0.31, (r=0, m=2)=0.29 -> marginal role=0.60 > 0.40, yet joint greedy MUST stop at N=2!
        m_gd = PrefixMUARGModel(d_input=16, d_model=32, max_nodes=5)
        m_gd.eval()

        def fake_step_dist(ctx_, prefix_roles_, prefix_edges_, disable_reverse_msg=False):
            t_cur = len(prefix_roles_)
            if t_cur == 0:
                return torch.tensor([1.0]), None
            if t_cur == 1:
                return torch.tensor([0.95, 0.05]), torch.tensor([[0.0, 1.0]])  # 2^1 = 2 masks
            # t_cur == 2: 2^2 = 4 masks
            node_p = torch.tensor([0.60, 0.40])  # [role 0 marginal=0.60, STOP=0.40]
            mask_p = torch.tensor([[0.0, 0.31 / 0.60, 0.29 / 0.60, 0.0]])  # joint: 0.31, 0.29
            return node_p, mask_p

        m_gd.step_distributions = fake_step_dist  # type: ignore[method-assign]
        traj_gd = m_gd.greedy_decode(h_bi, mx_bi, roles_bi, lam=0.05)
        self.assertEqual(traj_gd.num_nodes, 2)

    # 5. Zero-initialized LambdaAdaLN identity across distinct lambdas
    def test_zero_init_adaln_identity(self):
        d = 64
        adaln = LambdaAdaLN(d)
        x = torch.randn(5, d)
        c1 = torch.randn(d)
        c2 = torch.randn(d) * 5.0
        y1 = adaln(x, c1)
        y2 = adaln(x, c2)
        y_ln = adaln.ln(x)
        self.assertLess(float((y1 - y_ln).abs().max().item()), 1e-6)
        self.assertLess(float((y2 - y_ln).abs().max().item()), 1e-6)

    # 6. Chain-rule joint KL vs brute-force 9-action enumeration (2 roles, 2 predecessors)
    def test_chain_rule_joint_kl_exact_enum(self):
        torch.manual_seed(17)
        m_p = PrefixMUARGModel(d_input=16, d_model=32, max_nodes=5)
        m_q = copy.deepcopy(m_p)
        h_tok = torch.randn(4, 16)
        m_x = torch.ones(4)
        raw_roles = torch.randn(2, 16)  # R=2

        # Same params -> KL == 0.0
        ctx_p = m_p.encode_context(h_tok, m_x, raw_roles, 0.05)
        np_p, mp_p = m_p.step_distributions(ctx_p, [0, 1], [(0, 1)])
        kl_zero = float(PrefixMUARGModel.step_joint_kl(np_p, mp_p, np_p, mp_p).item())
        self.assertAlmostEqual(kl_zero, 0.0, places=6)

        # Perturb m_q weights
        with torch.no_grad():
            for p in m_q.parameters():
                p.add_(torch.randn_like(p) * 0.2)

        ctx_q = m_q.encode_context(h_tok, m_x, raw_roles, 0.05)
        np_q, mp_q = m_q.step_distributions(ctx_q, [0, 1], [(0, 1)])
        assert mp_p is not None and mp_q is not None

        # Closed-form chain-rule KL
        kl_closed = float(PrefixMUARGModel.step_joint_kl(np_p, mp_p, np_q, mp_q).item())

        # Brute-force enumerate all 1 + 2 * 4 = 9 joint actions
        p_all = [np_p[2]] + [np_p[r] * mp_p[r, m] for r in range(2) for m in range(4)]
        q_all = [np_q[2]] + [np_q[r] * mp_q[r, m] for r in range(2) for m in range(4)]
        p_t = torch.stack(p_all)
        q_t = torch.stack(q_all)
        self.assertAlmostEqual(float(p_t.sum().item()), 1.0, places=5)
        self.assertAlmostEqual(float(q_t.sum().item()), 1.0, places=5)
        kl_enum = float((p_t * (torch.log(p_t) - torch.log(q_t))).sum().item())

        self.assertAlmostEqual(kl_closed, kl_enum, delta=1e-6)

    # 7. Bellman delayed synergy, degradation, BUDGET_UNEXPANDED exclusion, and empty-root lambda switch
    def test_prefix_bellman_backup_and_root_switch(self):
        # (7a) Delayed synergy: Solo=0.95 -> Solver=0.90 -> Verifier=1.00 (lam=0)
        t_syn = PrefixTree("syn", max_nodes=5)
        k1 = t_syn.add_prefix((), (0, 0), score=0.95, cost=0.0, status=NodeStatus.EXPANDED)
        k2 = t_syn.add_prefix(k1, (1, 1), score=0.90, cost=0.0, status=NodeStatus.EXPANDED)
        k3 = t_syn.add_prefix(k2, (2, 2), score=1.00, cost=0.0, status=NodeStatus.BUDGET_UNEXPANDED)
        r_syn = bellman_backup(t_syn, lam=0.0)
        self.assertAlmostEqual(r_syn.q_star[k1][STOP_ACTION], 0.95)
        self.assertAlmostEqual(r_syn.q_star[k1][(1, 1)], 1.00)
        self.assertEqual(r_syn.best_terminal_traj[k1][(1, 1)], k3)
        # BUDGET_UNEXPANDED leaf k3 must NOT appear in trainable_prefixes!
        self.assertNotIn(k3, t_syn.trainable_prefixes())

        # (7b) Degradation: Solo=0.95 -> Solver=0.90 -> Bad3=0.10
        t_deg = PrefixTree("deg", max_nodes=5)
        d1 = t_deg.add_prefix((), (0, 0), score=0.95, cost=0.0, status=NodeStatus.EXPANDED)
        d2 = t_deg.add_prefix(d1, (1, 1), score=0.90, cost=0.0, status=NodeStatus.EXPANDED)
        d3 = t_deg.add_prefix(d2, (2, 2), score=0.10, cost=0.0, status=NodeStatus.BUDGET_UNEXPANDED)
        r_deg = bellman_backup(t_deg, lam=0.0)
        self.assertAlmostEqual(r_deg.q_star[d1][STOP_ACTION], 0.95)
        self.assertAlmostEqual(r_deg.q_star[d1][(1, 1)], 0.90)
        self.assertEqual(r_deg.best_terminal_traj[d1][STOP_ACTION], d1)
        self.assertNotIn(d3, t_deg.trainable_prefixes())

        # (7c) Empty root t=0 optimal first role switches across lambda:
        # Role A (id=0): cheap Solo s=0.90, c=0.2
        # Role B (id=1): Solo s=0.70, c=0.5 -> +Verifier s=1.00, c=1.0
        # At lam=0.05: A=0.89, B=0.95 -> Role B wins!
        # At lam=0.50: A=0.80, B=max(0.45, 0.50)=0.50 -> Role A wins!
        t_sw = PrefixTree("root_switch", max_nodes=5)
        t_sw.add_prefix((), (0, 0), score=0.90, cost=0.2, status=NodeStatus.BUDGET_UNEXPANDED)
        kb = t_sw.add_prefix((), (1, 0), score=0.70, cost=0.5, status=NodeStatus.EXPANDED)
        t_sw.add_prefix(kb, (0, 1), score=1.00, cost=1.0, status=NodeStatus.BUDGET_UNEXPANDED)

        r_low = bellman_backup(t_sw, lam=0.05)
        r_high = bellman_backup(t_sw, lam=0.50)
        self.assertGreater(r_low.q_star[()][(1, 0)], r_low.q_star[()][(0, 0)])
        self.assertGreater(r_high.q_star[()][(0, 0)], r_high.q_star[()][(1, 0)])

        # Train lambda-conditioned model on both lambdas and verify learned root role switch
        torch.manual_seed(7)
        m_sw = PrefixMUARGModel(d_input=16, d_model=32, max_nodes=5)
        ref_sw = copy.deepcopy(m_sw)
        opt = torch.optim.Adam(m_sw.parameters(), lr=1e-2)
        h_tok = torch.randn(4, 16)
        m_x = torch.ones(4)
        roles = torch.randn(2, 16)

        for _ in range(120):
            opt.zero_grad()
            l1, _ = prefix_listwise_loss(m_sw, ref_sw, h_tok, m_x, roles, t_sw, lam=0.05, tau_temp=0.05, beta_kl=0.01)
            l2, _ = prefix_listwise_loss(m_sw, ref_sw, h_tok, m_x, roles, t_sw, lam=0.50, tau_temp=0.05, beta_kl=0.01)
            (l1 + l2).backward()
            opt.step()

        m_sw.eval()
        traj_low = m_sw.greedy_decode(h_tok, m_x, roles, lam=0.05)
        traj_high = m_sw.greedy_decode(h_tok, m_x, roles, lam=0.50)
        self.assertEqual(traj_low.roles[0], 1)   # Small lambda -> Role B
        self.assertEqual(traj_high.roles[0], 0)  # Large lambda -> Role A

        # (7d) Guard: expanding a MAX_NODES prefix must raise ValueError and preserve status
        t_max = PrefixTree("max_guard", max_nodes=2)
        m1 = t_max.add_prefix((), (0, 0), score=0.5, cost=0.1, status=NodeStatus.EXPANDED)
        m2 = t_max.add_prefix(m1, (1, 1), score=0.8, cost=0.2)
        self.assertEqual(t_max.nodes[m2].status, NodeStatus.MAX_NODES)
        with self.assertRaises(ValueError):
            t_max.add_prefix(m2, (0, 1), score=1.0, cost=0.3)
        self.assertEqual(t_max.nodes[m2].status, NodeStatus.MAX_NODES)

        # (7e) Warm-Start decision-step normalized MLE loss check: D(tau) = 2*N - 1 + I[N < max_nodes]
        traj_3 = Trajectory(((0, 0), (1, 1), (0, 2)))  # N=3 < max_nodes=5 -> D=6
        ws_loss = float(warm_start_mle_loss(m_sw, h_tok, m_x, roles, traj_3, lam=0.05).item())
        raw_lp = float(m_sw.trajectory_log_prob(h_tok, m_x, roles, traj_3, lam=0.05).item())
        self.assertAlmostEqual(ws_loss, -raw_lp / 6.0, places=6)

    # 8. Frontier-leaf-only decision wiring & N=1 Solo Bypass
    def test_frontier_leaf_decision_wiring(self):
        decision_calls = []

        def mock_worker(idx, role_id, task, preds):
            return f"w{idx}(r{role_id},preds={sorted(preds.keys())})"

        def mock_decision(task, frontier_outs):
            decision_calls.append(sorted(frontier_outs.keys()))
            return "AGG:" + ",".join(str(k) for k in sorted(frontier_outs.keys()))

        ex = FrontierDAGExecutor(mock_worker, mock_decision)

        # (8a) N=1 Solo Bypass -> decision_node called 0 times!
        ans1, tr1 = ex.run(Trajectory(((0, 0),)), "q1")
        self.assertEqual(len(decision_calls), 0)
        self.assertTrue(tr1["solo_bypass"])
        self.assertEqual(ans1, "w0(r0,preds=[])")

        # (8b) Chain 0 -> 1 -> 2 -> ONLY node 2 wired to decision_node!
        ans2, tr2 = ex.run(Trajectory(((0, 0), (1, 1), (2, 2))), "q2")
        self.assertEqual(decision_calls[-1], [2])
        self.assertEqual(tr2["frontier_leaves"], [2])
        self.assertEqual(ans2, "AGG:2")

        # (8c) Two-branch: 0 -> 2, 1 isolated -> ONLY leaves {1, 2} wired; node 0 isolated!
        ans3, tr3 = ex.run(Trajectory(((0, 0), (1, 0), (2, 1))), "q3")
        self.assertEqual(decision_calls[-1], [1, 2])
        self.assertEqual(tr3["frontier_leaves"], [1, 2])
        self.assertEqual(ans3, "AGG:1,2")

        # (8d) Canonical execution order invariance: [B=1, A=0] vs [A=0, B=1] produce IDENTICAL prompts!
        log_ba, log_ab = [], []

        def make_rec_ex(log_list):
            def wf(idx, rid, task, preds):
                msg = (idx, rid, task, tuple(sorted(preds.items())))
                log_list.append(("W", msg))
                return f"out_{idx}_r{rid}"

            def df(task, fouts):
                msg = (task, tuple(fouts.items()))
                log_list.append(("D", msg))
                return "FINAL"

            return FrontierDAGExecutor(wf, df)

        make_rec_ex(log_ba).run(Trajectory(((1, 0), (0, 0))), "same_q")
        make_rec_ex(log_ab).run(Trajectory(((0, 0), (1, 0))), "same_q")
        self.assertEqual(log_ba, log_ab)

    # 9. TaskId grouped split zero leakage
    def test_task_id_grouped_split_zero_leakage(self):
        items = [{"task_id": f"task_{i}", "graph_idx": j} for i in range(40) for j in range(4)]
        tr, va = group_split_by_task_id(items, val_ratio=0.2, seed=42)
        tr_ids = {x["task_id"] for x in tr}
        va_ids = {x["task_id"] for x in va}
        self.assertEqual(tr_ids & va_ids, set())
        self.assertEqual(len(tr_ids) + len(va_ids), 40)
        self.assertEqual(len(va_ids), 8)

    # 10. Static check: entire inference call chain accepts ZERO training/label/oracle arguments
    def test_no_inference_leakage_static_check(self):
        forbidden = {"gold", "answer", "reward", "score", "cost", "is_correct", "tokens", "tree", "y"}
        inference_chain = [
            PrefixMUARGModel.greedy_decode,
            PrefixMUARGModel.greedy_decode_text,
            PrefixMUARGModel.encode_context,
            PrefixMUARGModel.step_distributions,
            FDAGNNEncoder.forward,
            OrthoCovModule.forward,
        ]
        for fn in inference_chain:
            params = set(inspect.signature(fn).parameters.keys())
            self.assertEqual(params & forbidden, set(), f"Forbidden supervision arg in {fn}: {params & forbidden}")


if __name__ == "__main__":
    unittest.main()
