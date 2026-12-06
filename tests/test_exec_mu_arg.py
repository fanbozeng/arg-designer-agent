"""Zero-API unit tests for EXEC-MU-ARG core invariants."""

import math
import unittest

import numpy as np
import torch

from prefix_mu_arg.exec_mu_arg import (
    ACTION_PARALLEL,
    ACTION_STOP,
    ACTION_VERIFY,
    ExecFDAGNNController,
    OnlineStepRecord,
    build_online_state_features,
    compute_exec_orthocov_residual,
    compute_online_bellman_targets,
    confidence_weighted_vote,
    extract_logprob_stats,
    extract_lp_vector,
    fit_calibrated_risk_base,
    select_orthogonal_role_order,
    simulate_policy_on_task,
    train_exec_fdagnn_controller,
    train_exec_mu_policy,
)


class TestExecMUARG(unittest.TestCase):
    def test_logprob_stats_confident_vs_uncertain(self) -> None:
        conf_payload = [
            {"token": "A", "logprob": -0.01, "top_logprobs": [{"token": "A", "logprob": -0.01}, {"token": "B", "logprob": -5.0}]}
            for _ in range(10)
        ]
        unc_payload = [
            {"token": "A", "logprob": -0.7, "top_logprobs": [{"token": "A", "logprob": -0.7}, {"token": "B", "logprob": -0.75}]}
            for _ in range(10)
        ]
        s_conf = extract_logprob_stats(conf_payload, completion_tokens=50)
        s_unc = extract_logprob_stats(unc_payload, completion_tokens=50)
        self.assertGreater(s_conf["ans_lp"], s_unc["ans_lp"])
        self.assertLess(s_conf["ans_entropy"], s_unc["ans_entropy"])
        self.assertGreater(s_conf["ans_margin"], s_unc["ans_margin"])

    def test_orthogonal_role_order_anchors_first_and_distinct(self) -> None:
        torch.manual_seed(0)
        role_embs = torch.randn(11, 32)
        task_emb = torch.randn(32)
        order = select_orthogonal_role_order(task_emb, role_embs, anchor_role_id=5, max_nodes=5)
        self.assertEqual(order[0], 5)
        self.assertEqual(len(order), 5)
        self.assertEqual(len(set(order)), 5)

    def test_exec_orthocov_residual_bounds(self) -> None:
        e1 = torch.tensor([1.0, 0.0, 0.0])
        e2_same = torch.tensor([1.0, 0.0, 0.0])
        e2_ortho = torch.tensor([0.0, 1.0, 0.0])
        self.assertAlmostEqual(compute_exec_orthocov_residual([e1]), 1.0, places=5)
        self.assertLess(compute_exec_orthocov_residual([e1, e2_same]), 0.01)
        self.assertGreater(compute_exec_orthocov_residual([e1, e2_ortho]), 0.99)

    def test_confidence_weighted_vote_breaks_tie_by_logprob(self) -> None:
        v = confidence_weighted_vote(["a", "b"], ["A", "B"], [-0.05, -1.5])
        self.assertEqual(v["pred_raw"], "A")
        self.assertEqual(v["is_unanimous"], 0.0)
        self.assertGreater(v["conf_vote_margin"], 0.5)

        v_unam = confidence_weighted_vote(["a", "a"], ["A", "A"], [-0.1, -0.2])
        self.assertEqual(v_unam["is_unanimous"], 1.0)
        self.assertEqual(v_unam["agreement_ratio"], 1.0)

    def test_bellman_targets_exact_dp_and_training(self) -> None:
        # Synthetic task where step 1 is wrong (0.0), step 2 disagrees and VERIFY fixes it (1.0)
        f1 = np.zeros(22, dtype=np.float32)
        f2 = np.ones(22, dtype=np.float32)
        steps = [
            OnlineStepRecord(1, f1, True, 0.0, 1000, None, None),
            OnlineStepRecord(2, f2, False, 0.0, 2000, 1.0, 3500),
            OnlineStepRecord(3, f2, False, 0.0, 3000, 1.0, 4500),
        ]
        q_star = compute_online_bellman_targets(steps, lam=0.05, c_ref=5000.0, allow_verify=True)
        # Verify at step 2 gives 1.0 - 0.05*(3500/5000) = 0.965 > step 3 verify (0.955)
        self.assertAlmostEqual(q_star[2][ACTION_VERIFY], 0.965, places=5)
        self.assertAlmostEqual(q_star[1][ACTION_PARALLEL], 0.965, places=5)
        self.assertGreater(q_star[1][ACTION_PARALLEL], q_star[1][ACTION_STOP])

        # Verify training converges to optimal action sequence on synthetic data
        model, mean, std, log = train_exec_mu_policy(
            {0.05: [steps] * 6}, [steps], c_ref=5000.0, lam_eval=0.05, allow_verify=True, epochs=60, seed=42
        )
        out = simulate_policy_on_task(model, steps, mean, std, lam=0.05, c_ref=5000.0, allow_verify=True)
        self.assertTrue(out["used_verify"])
        self.assertEqual(out["stop_step"], 2)
        self.assertAlmostEqual(out["score"], 1.0, places=5)

    def test_exec_fdagnn_zero_init_parity_and_gradients(self) -> None:
        torch.manual_seed(42)
        ctrl = ExecFDAGNNController(d_input=384, d_model=64, lp_dim=6, max_nodes=6, num_gnn_layers=2)
        task_emb = torch.randn(384)
        role_embs = torch.randn(3, 384)
        resp_embs = torch.randn(3, 384)
        lp_vecs = torch.randn(3, 6)
        edges = [(0, 2), (1, 2)]  # Multi-parent fan-in verifier topology

        # 1. Exact zero-init residual identity
        delta = ctrl.forward_residual(task_emb, role_embs, resp_embs, lp_vecs, edges=edges, lam=0.05, base_margin=0.12)
        self.assertAlmostEqual(float(delta.item()), 0.0, places=7)

        # 2. Gradient flows cleanly through res_head, LambdaAdaLN, and F-DAGNN
        loss = (delta - 0.1) ** 2
        loss.backward()
        self.assertIsNotNone(ctrl.res_head.weight.grad)
        self.assertGreater(float(ctrl.res_head.weight.grad.abs().sum().item()), 0.0)
        self.assertTrue(any(p.grad is not None for p in ctrl.dec_adaln.parameters()))
        self.assertTrue(any(p.grad is not None for p in ctrl.gnn.parameters()))

    def test_train_exec_fdagnn_controller_smoke(self) -> None:
        torch.manual_seed(42)
        recs = []
        for i in range(12):
            is_wrong = i % 2 == 0
            lp = {
                "mean_lp": -0.3 if is_wrong else -0.05,
                "p05_lp": -1.2 if is_wrong else -0.2,
                "ans_lp": -0.4 if is_wrong else -0.02,
                "ans_entropy": 0.6 if is_wrong else 0.05,
                "ans_margin": 0.4 if is_wrong else 0.95,
                "len_norm": 0.9 if is_wrong else 0.3,
            }
            recs.append({
                "task_emb": torch.randn(384),
                "solo_role_emb": torch.randn(384),
                "solo_resp_emb": torch.randn(384),
                "solo_lp_stats": lp,
                "solo_score": 0.0 if is_wrong else 1.0,
                "solo_em": 0.0 if is_wrong else 1.0,
                "solo_tokens": 900,
                "panel_score": 1.0,
                "panel_tokens": 5000,
            })
        rb, ctrl, log = train_exec_fdagnn_controller(recs[:8], recs[8:], c_ref=7000.0, lam_eval=0.05, epochs=5, seed=42)
        self.assertGreaterEqual(log["best_val_u"], log["base_val_u"] - 1e-9)
        self.assertGreater(rb.bayes_threshold(0.15), rb.bayes_threshold(0.0))


if __name__ == "__main__":
    unittest.main()

