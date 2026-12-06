"""Prefix-MU-ARG neural architecture: LambdaAdaLN, F-DAGNN, OrthoCov, and Joint-Mask Decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from prefix_mu_arg.canonical import (
    Trajectory,
    dag_topological_coords,
    mask_int_to_list,
)


@dataclass
class EncodedContext:
    """Bundled task, role, and lambda representations shared across autoregressive steps."""

    z_tok: torch.Tensor
    m_x: torch.Tensor
    z_0: torch.Tensor
    all_role_embs: torch.Tensor
    c_lam: torch.Tensor


def _append_mask_edges(prefix_edges: List[Tuple[int, int]], t: int, mask_int: int) -> None:
    """Append directed edges (u, t) for every active bit u in mask_int."""
    for u in range(t):
        if (mask_int >> u) & 1:
            prefix_edges.append((u, t))


def _sinusoidal_lambda_encoding(lam: torch.Tensor, dim: int = 64, lam_scale: float = 0.05) -> torch.Tensor:
    """Encode scalar or [B] lambda >= 0 via log-scale sinusoidal features -> [..., dim]."""
    scaled = torch.log1p(torch.clamp(lam, min=0.0) / lam_scale).unsqueeze(-1)  # [..., 1]
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=lam.device, dtype=lam.dtype) * (-math.log(10000.0) / max(half - 1, 1))
    )
    angles = scaled * freqs  # [..., half]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class LambdaAdaLN(nn.Module):
    """Zero-initialized lambda-conditioned Adaptive LayerNorm (AdaLN-Zero)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.proj_alpha = nn.Linear(d_model, d_model)
        self.proj_beta = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.proj_alpha.weight)
        nn.init.zeros_(self.proj_alpha.bias)
        nn.init.zeros_(self.proj_beta.weight)
        nn.init.zeros_(self.proj_beta.bias)

    def forward(self, x: torch.Tensor, c_lam: torch.Tensor) -> torch.Tensor:
        """Apply AdaLN to x ([..., d]) conditioned on c_lam ([d] or broadcastable [..., d])."""
        alpha = self.proj_alpha(c_lam)
        beta = self.proj_beta(c_lam)
        return (1.0 + alpha) * self.ln(x) + beta


class FDAGNNLayer(nn.Module):
    """One layer of bidirectional (forward premise + reverse verification) attention message passing."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.scale = 1.0 / math.sqrt(d_model)

        self.q_fwd = nn.Linear(d_model, d_model, bias=False)
        self.k_fwd = nn.Linear(d_model, d_model, bias=False)
        self.v_fwd = nn.Linear(d_model, d_model, bias=False)

        self.q_rev = nn.Linear(d_model, d_model, bias=False)
        self.k_rev = nn.Linear(d_model, d_model, bias=False)
        self.v_rev = nn.Linear(d_model, d_model, bias=False)

        self.adaln = LambdaAdaLN(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def _neighbor_attention(
        self,
        h: torch.Tensor,
        nbrs: Sequence[Sequence[int]],
        q_proj: nn.Linear,
        k_proj: nn.Linear,
        v_proj: nn.Linear,
    ) -> torch.Tensor:
        out = torch.zeros_like(h)
        q, k, v = q_proj(h), k_proj(h), v_proj(h)
        for u, n_list in enumerate(nbrs):
            if n_list:
                idx = torch.tensor(n_list, device=h.device, dtype=torch.long)
                scores = (k[idx] @ q[u]) * self.scale
                attn = F.softmax(scores, dim=0)
                out[u] = (attn.unsqueeze(-1) * v[idx]).sum(dim=0)
        return out

    def forward(
        self,
        h: torch.Tensor,
        edges: Sequence[Tuple[int, int]],
        c_lam: torch.Tensor,
        disable_reverse_msg: bool = False,
    ) -> torch.Tensor:
        """h: [t, d], edges: list of (u, v) with u < v, c_lam: [d] -> [t, d]."""
        t = h.shape[0]
        m_fwd = torch.zeros_like(h)
        m_rev = torch.zeros_like(h)

        if len(edges) > 0:
            in_nbrs: List[List[int]] = [[] for _ in range(t)]
            out_nbrs: List[List[int]] = [[] for _ in range(t)]
            for u, v in edges:
                in_nbrs[v].append(u)
                out_nbrs[u].append(v)
            m_fwd = self._neighbor_attention(h, in_nbrs, self.q_fwd, self.k_fwd, self.v_fwd)
            if not disable_reverse_msg:
                m_rev = self._neighbor_attention(h, out_nbrs, self.q_rev, self.k_rev, self.v_rev)

        h_norm = self.adaln(h + m_fwd + m_rev, c_lam)
        return h + self.ffn(h_norm)


class FDAGNNEncoder(nn.Module):
    """Frontier-Aware Bidirectional Directed Graph Encoder (L=2 layers)."""

    def __init__(self, d_model: int, max_nodes: int = 5, num_layers: int = 2):
        super().__init__()
        self.d_model = d_model
        self.max_nodes = max_nodes
        self.in_deg_emb = nn.Embedding(max_nodes + 1, d_model)
        self.out_deg_emb = nn.Embedding(max_nodes + 1, d_model)
        self.depth_emb = nn.Embedding(max_nodes + 1, d_model)
        self.w_front = nn.Parameter(torch.randn(d_model) * 0.02)
        self.init_adaln = LambdaAdaLN(d_model)
        self.layers = nn.ModuleList([FDAGNNLayer(d_model) for _ in range(num_layers)])

    def forward(
        self,
        prefix_role_embs: torch.Tensor,
        edges: Sequence[Tuple[int, int]],
        c_lam: torch.Tensor,
        disable_reverse_msg: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        """Encode prefix DAG G_{<t}.

        Args:
            prefix_role_embs: [t, d] (t >= 0)
            edges: list of (u, v) with 0 <= u < v < t
            c_lam: [d]
        Returns:
            h_nodes: [t, d] dynamic node states
            g_bar: [d] global subgraph summary
            f_bar: [d] unconsumed frontier summary
            frontier_flags: list[int] of length t
        """
        t = prefix_role_embs.shape[0]
        if t == 0:
            zeros = torch.zeros(self.d_model, device=c_lam.device, dtype=c_lam.dtype)
            return prefix_role_embs, zeros, zeros, []

        in_deg, out_deg, depth, frontier = dag_topological_coords(t, edges)
        dev = prefix_role_embs.device
        in_t = torch.tensor(in_deg, device=dev, dtype=torch.long).clamp(max=self.max_nodes)
        out_t = torch.tensor(out_deg, device=dev, dtype=torch.long).clamp(max=self.max_nodes)
        dep_t = torch.tensor(depth, device=dev, dtype=torch.long).clamp(max=self.max_nodes)
        front_t = torch.tensor(frontier, device=dev, dtype=prefix_role_embs.dtype).unsqueeze(-1)  # [t, 1]

        struct = self.in_deg_emb(in_t) + self.out_deg_emb(out_t) + self.depth_emb(dep_t) + front_t * self.w_front
        h = self.init_adaln(prefix_role_embs + struct, c_lam)
        for layer in self.layers:
            h = layer(h, edges, c_lam, disable_reverse_msg=disable_reverse_msg)

        g_bar = h.mean(dim=0)
        f_bar = (front_t * h).sum(dim=0) / front_t.sum().clamp(min=1.0)
        return h, g_bar, f_bar, frontier


class OrthoCovModule(nn.Module):
    """Tikhonov-damped orthogonal subspace coverage residual with cascaded full-role projection."""

    def __init__(self, d_model: int, eta: float = 1e-3):
        super().__init__()
        self.d_model = d_model
        self.eta = eta
        self.w_ret = nn.Parameter(torch.zeros(d_model))
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.q_adaln = LambdaAdaLN(d_model)
        self.scale = 1.0 / math.sqrt(d_model)

    @staticmethod
    def _project_rows(x: torch.Tensor, basis: torch.Tensor, eta: float) -> torch.Tensor:
        """Compute x @ (basis^T (basis basis^T + eta I)^{-1} basis) in O(L t d + t^3) via Cholesky.

        Args:
            x: [..., d]
            basis: [k, d] (k >= 1)
        """
        k = basis.shape[0]
        gram = basis @ basis.t() + eta * torch.eye(k, device=basis.device, dtype=basis.dtype)  # [k, k]
        L = torch.linalg.cholesky(gram)
        # x @ basis^T -> [..., k]
        xb = x @ basis.t()
        # Solve gram @ y = xb^T -> y^T = xb @ gram^{-1}
        orig_shape = xb.shape
        xb_2d = xb.reshape(-1, k).t()  # [k, M]
        sol = torch.cholesky_solve(xb_2d, L).t().reshape(orig_shape)  # [..., k]
        return sol @ basis  # [..., d]

    def orthogonal_residual_vecs(self, vecs: torch.Tensor, prefix_role_embs: torch.Tensor) -> torch.Tensor:
        """Compute (I - P_{<t}) @ vecs^T (returned as [..., d])."""
        if prefix_role_embs.shape[0] == 0:
            return vecs
        return vecs - self._project_rows(vecs, prefix_role_embs, self.eta)

    def compute_delta_t(
        self,
        z_0: torch.Tensor,
        all_role_embs: torch.Tensor,
        prefix_role_embs: torch.Tensor,
    ) -> torch.Tensor:
        """Cascaded full-role subspace uncovered energy ratio delta_t in (0, 1]."""
        if prefix_role_embs.shape[0] == 0:
            return torch.tensor(1.0, device=z_0.device, dtype=z_0.dtype)
        z_r = self._project_rows(z_0.unsqueeze(0), all_role_embs, self.eta).squeeze(0)  # [d]
        z_r_norm = torch.linalg.norm(z_r)
        rem = self.orthogonal_residual_vecs(z_r.unsqueeze(0), prefix_role_embs).squeeze(0)
        return torch.linalg.norm(rem) / (z_r_norm + 1e-8)

    def forward(
        self,
        ctx: EncodedContext,
        prefix_role_embs: torch.Tensor,
        g_bar: torch.Tensor,
        f_bar: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (q_t [d], d_rem [d], delta_t scalar)."""
        t = prefix_role_embs.shape[0]
        if t == 0:
            z_rem = ctx.z_tok
        else:
            proj = self._project_rows(ctx.z_tok, prefix_role_embs, self.eta)
            z_rem = ctx.z_tok - proj * torch.sigmoid(self.w_ret)

        delta_t = self.compute_delta_t(ctx.z_0, ctx.all_role_embs, prefix_role_embs)
        q_t = self.q_adaln(ctx.z_0 + g_bar + f_bar, ctx.c_lam)  # [d]

        keys = self.w_k(z_rem)  # [L_x, d]
        vals = self.w_v(z_rem)  # [L_x, d]
        scores = (keys @ q_t) * self.scale  # [L_x]
        scores = scores.masked_fill(ctx.m_x <= 0.5, -1e9)
        attn = F.softmax(scores, dim=0)  # [L_x]
        d_rem = (attn.unsqueeze(-1) * vals).sum(dim=0)  # [d]
        return q_t, d_rem, delta_t


class PrefixMUARGModel(nn.Module):
    """Complete Prefix-MU-ARG autoregressive DAG policy with joint 2^t edge-mask categorical head."""

    def __init__(
        self,
        d_input: int = 384,
        d_model: int = 256,
        max_nodes: int = 5,
        num_gnn_layers: int = 2,
        eta: float = 1e-3,
        lam_dim: int = 64,
    ):
        super().__init__()
        self.d_input = d_input
        self.d_model = d_model
        self.max_nodes = max_nodes
        self.lam_dim = lam_dim
        self.scale = 1.0 / math.sqrt(d_model)

        self.tok_proj = nn.Sequential(nn.Linear(d_input, d_model), nn.LayerNorm(d_model))
        self.role_proj = nn.Sequential(
            nn.Linear(d_input, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.e_stop = nn.Parameter(torch.randn(d_model) * 0.02)
        self.b_stop = nn.Parameter(torch.zeros(1))
        self.w_delta = nn.Parameter(torch.tensor(1.0))
        self.kappa = nn.Parameter(torch.tensor(1.0))

        self.lam_mlp = nn.Sequential(
            nn.Linear(lam_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.w_stop_lam = nn.Linear(d_model, 1, bias=False)

        self.gnn = FDAGNNEncoder(d_model=d_model, max_nodes=max_nodes, num_layers=num_gnn_layers)
        self.orthocov = OrthoCovModule(d_model=d_model, eta=eta)

        self.dec_proj = nn.Linear(d_model * 2, d_model)
        self.dec_adaln = LambdaAdaLN(d_model)

        # Joint 2^t edge-mask categorical head
        self.card_emb = nn.Embedding(max_nodes + 1, d_model)
        self.mask_src = nn.Linear(d_model, d_model)
        self.mask_dst = nn.Linear(d_model, d_model)
        self.mask_ctx = nn.Linear(d_model, d_model)
        self.mask_adaln = LambdaAdaLN(d_model)
        self.mask_out = nn.Linear(d_model, 1)

    def encode_task(self, h_tok: torch.Tensor, m_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project frozen token states [L_x, d_input] -> (z_tok [L_x, d], z_0 [d])."""
        z_tok = self.tok_proj(h_tok)
        w = m_x.float().unsqueeze(-1)
        z_0 = (z_tok * w).sum(dim=0) / w.sum().clamp(min=1.0)
        return z_tok, z_0

    def encode_roles(self, raw_role_embs: torch.Tensor) -> torch.Tensor:
        """Project & L2-normalize role description embeddings [R, d_input] -> [R, d] on S^{d-1}."""
        e = self.role_proj(raw_role_embs)
        return F.normalize(e, p=2, dim=-1, eps=1e-8)

    def encode_lambda(self, lam: float | torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        lam_t = lam if isinstance(lam, torch.Tensor) else torch.tensor(float(lam), device=device, dtype=dtype)
        return self.lam_mlp(_sinusoidal_lambda_encoding(lam_t, dim=self.lam_dim))

    def encode_context(
        self,
        h_tok: torch.Tensor,
        m_x: torch.Tensor,
        raw_role_embs: torch.Tensor,
        lam: float | torch.Tensor,
    ) -> EncodedContext:
        """Encode task tokens, normalized roles, and lambda once into an EncodedContext."""
        z_tok, z_0 = self.encode_task(h_tok, m_x)
        all_role_embs = self.encode_roles(raw_role_embs)
        c_lam = self.encode_lambda(lam, z_tok.device, z_tok.dtype)
        return EncodedContext(z_tok=z_tok, m_x=m_x, z_0=z_0, all_role_embs=all_role_embs, c_lam=c_lam)

    def step_distributions(
        self,
        ctx: EncodedContext,
        prefix_roles: Sequence[int],
        prefix_edges: Sequence[Tuple[int, int]],
        disable_reverse_msg: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute step-t node/STOP distribution and (for t >= 1) per-role 2^t mask distributions.

        Returns:
            node_probs: [R] if t == 0; [R + 1] (last index = STOP) if 1 <= t < max_nodes;
                        [R + 1] with 1.0 at STOP if t == max_nodes.
            mask_probs: None if t == 0 or t == max_nodes; else [R, 2^t] categorical mask probs.
        """
        t = len(prefix_roles)
        R = ctx.all_role_embs.shape[0]
        dev, dtype = ctx.all_role_embs.device, ctx.all_role_embs.dtype

        if t >= self.max_nodes:
            node_probs = torch.zeros(R + 1, device=dev, dtype=dtype)
            node_probs[R] = 1.0
            return node_probs, None

        if t == 0:
            prefix_embs = torch.empty((0, self.d_model), device=dev, dtype=dtype)
        else:
            idx = torch.tensor(prefix_roles, device=dev, dtype=torch.long)
            prefix_embs = ctx.all_role_embs[idx]

        h_nodes, g_bar, f_bar, _ = self.gnn(prefix_embs, prefix_edges, ctx.c_lam, disable_reverse_msg=disable_reverse_msg)
        q_t, d_rem, delta_t = self.orthocov(ctx, prefix_embs, g_bar, f_bar)
        u_dec = self.dec_adaln(self.dec_proj(torch.cat([q_t, d_rem], dim=-1)), ctx.c_lam)  # [d]

        # Role logits: [R]
        ortho_roles = self.orthocov.orthogonal_residual_vecs(ctx.all_role_embs, prefix_embs)  # [R, d]
        role_logits = ((ctx.all_role_embs @ u_dec) + self.kappa * (ortho_roles @ d_rem)) * self.scale  # [R]

        if t == 0:
            return F.softmax(role_logits, dim=-1), None

        # STOP logit: scalar
        stop_logit = (
            torch.dot(u_dec, self.e_stop) * self.scale
            + self.w_delta * (1.0 - delta_t)
            + self.w_stop_lam(ctx.c_lam).squeeze(-1)
            + self.b_stop.squeeze(-1)
        )
        node_logits = torch.cat([role_logits, stop_logit.unsqueeze(0)], dim=0)  # [R + 1]
        node_probs = F.softmax(node_logits, dim=-1)

        # Joint 2^t edge-mask categorical distribution for each role r in 0..R-1
        num_masks = 1 << t
        mask_mat = torch.tensor(
            [mask_int_to_list(m_int, t) for m_int in range(num_masks)],
            device=dev,
            dtype=dtype,
        )  # [2^t, t]
        h_mask = mask_mat @ h_nodes  # [2^t, d]
        card_idx = mask_mat.sum(dim=-1).long()  # [2^t]
        src_feat = self.mask_src(h_mask) + self.card_emb(card_idx)  # [2^t, d]
        dst_feat = self.mask_dst(ctx.all_role_embs)  # [R, d]
        ctx_feat = self.mask_ctx(u_dec)  # [d]

        # Broadcast to [R, 2^t, d]
        combined = src_feat.unsqueeze(0) + dst_feat.unsqueeze(1) + ctx_feat.view(1, 1, -1)
        mask_logits = self.mask_out(F.gelu(self.mask_adaln(combined, ctx.c_lam))).squeeze(-1)  # [R, 2^t]
        mask_probs = F.softmax(mask_logits, dim=-1)  # [R, 2^t]
        return node_probs, mask_probs

    def trajectory_log_prob(
        self,
        h_tok: torch.Tensor,
        m_x: torch.Tensor,
        raw_role_embs: torch.Tensor,
        traj: Trajectory,
        lam: float,
    ) -> torch.Tensor:
        """Exact closed-form log pi_theta(tau | x, lam) for ordered trajectory tau."""
        ctx = self.encode_context(h_tok, m_x, raw_role_embs, lam)
        R = ctx.all_role_embs.shape[0]
        eps = 1e-12

        log_p = torch.tensor(0.0, device=ctx.z_tok.device, dtype=ctx.z_tok.dtype)
        prefix_roles: List[int] = []
        prefix_edges: List[Tuple[int, int]] = []

        for t, (r_t, m_t) in enumerate(traj.steps):
            node_probs, mask_probs = self.step_distributions(ctx, prefix_roles, prefix_edges)
            log_p = log_p + torch.log(node_probs[r_t].clamp(min=eps))
            if t >= 1:
                assert mask_probs is not None
                log_p = log_p + torch.log(mask_probs[r_t, m_t].clamp(min=eps))
                _append_mask_edges(prefix_edges, t, m_t)
            prefix_roles.append(r_t)

        if traj.num_nodes < self.max_nodes:
            node_probs, _ = self.step_distributions(ctx, prefix_roles, prefix_edges)
            log_p = log_p + torch.log(node_probs[R].clamp(min=eps))
        return log_p

    @torch.no_grad()
    def sample(
        self,
        h_tok: torch.Tensor,
        m_x: torch.Tensor,
        raw_role_embs: torch.Tensor,
        lam: float,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Trajectory, float]:
        """Sample an ordered trajectory tau ~ pi_theta(. | x, lam) and return (tau, sum_log_prob)."""
        ctx = self.encode_context(h_tok, m_x, raw_role_embs, lam)
        R = ctx.all_role_embs.shape[0]
        eps = 1e-12

        steps: List[Tuple[int, int]] = []
        prefix_roles: List[int] = []
        prefix_edges: List[Tuple[int, int]] = []
        total_lp = 0.0

        for t in range(self.max_nodes):
            node_probs, mask_probs = self.step_distributions(ctx, prefix_roles, prefix_edges)
            a_node = int(torch.multinomial(node_probs, 1, generator=generator).item())
            total_lp += float(torch.log(node_probs[a_node].clamp(min=eps)).item())
            if t >= 1 and a_node == R:  # STOP
                break
            if t == 0:
                m_t = 0
            else:
                assert mask_probs is not None
                m_t = int(torch.multinomial(mask_probs[a_node], 1, generator=generator).item())
                total_lp += float(torch.log(mask_probs[a_node, m_t].clamp(min=eps)).item())
                _append_mask_edges(prefix_edges, t, m_t)
            steps.append((a_node, m_t))
            prefix_roles.append(a_node)

        return Trajectory(tuple(steps)), total_lp

    @torch.no_grad()
    def greedy_decode(
        self,
        h_tok: torch.Tensor,
        m_x: torch.Tensor,
        raw_role_embs: torch.Tensor,
        lam: float,
    ) -> Trajectory:
        """Inference-only joint-action greedy decoding (zero access to gold/reward/cost)."""
        ctx = self.encode_context(h_tok, m_x, raw_role_embs, lam)
        R = ctx.all_role_embs.shape[0]

        steps: List[Tuple[int, int]] = []
        prefix_roles: List[int] = []
        prefix_edges: List[Tuple[int, int]] = []

        for t in range(self.max_nodes):
            node_probs, mask_probs = self.step_distributions(ctx, prefix_roles, prefix_edges)
            if t == 0:
                r0 = int(torch.argmax(node_probs).item())
                steps.append((r0, 0))
                prefix_roles.append(r0)
            else:
                assert mask_probs is not None
                expected_masks = 1 << t
                if mask_probs.shape[1] != expected_masks:
                    raise ValueError(
                        f"mask_probs has {mask_probs.shape[1]} masks at step t={t}, expected {expected_masks}."
                    )
                stop_p = float(node_probs[R].item())
                joint_probs = node_probs[:R].unsqueeze(-1) * mask_probs  # [R, 2^t]
                best_flat = int(torch.argmax(joint_probs).item())
                best_r = best_flat // mask_probs.shape[1]
                best_m = best_flat % mask_probs.shape[1]
                best_exp_p = float(joint_probs[best_r, best_m].item())
                if stop_p >= best_exp_p:
                    break
                steps.append((best_r, best_m))
                prefix_roles.append(best_r)
                _append_mask_edges(prefix_edges, t, best_m)

        return Trajectory(tuple(steps))

    @torch.no_grad()
    def greedy_decode_text(
        self,
        task_text: str,
        lam: float,
        encoder: "FrozenMiniLMTokenEncoder",
        raw_role_embs: torch.Tensor,
    ) -> Trajectory:
        """End-to-end text-to-DAG inference entry (zero access to gold/reward/cost)."""
        h_tok, m_x = encoder.encode_task_tokens(task_text, device=raw_role_embs.device)
        return self.greedy_decode(h_tok, m_x, raw_role_embs, lam)

    @staticmethod
    def step_joint_kl(
        node_probs_p: torch.Tensor,
        mask_probs_p: Optional[torch.Tensor],
        node_probs_q: torch.Tensor,
        mask_probs_q: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Exact chain-rule KL(P || Q) over joint action space {STOP} U (R x {0,1}^t)."""
        eps = 1e-12
        p_n = node_probs_p.clamp(min=eps)
        q_n = node_probs_q.clamp(min=eps)
        kl_node = (p_n * (torch.log(p_n) - torch.log(q_n))).sum()

        if mask_probs_p is None or mask_probs_q is None:
            return kl_node

        R = mask_probs_p.shape[0]
        p_m = mask_probs_p.clamp(min=eps)
        q_m = mask_probs_q.clamp(min=eps)
        kl_mask_per_role = (p_m * (torch.log(p_m) - torch.log(q_m))).sum(dim=-1)  # [R]
        return kl_node + (node_probs_p[:R] * kl_mask_per_role).sum()


class FrozenMiniLMTokenEncoder:
    """Frozen all-MiniLM-L6-v2 extractor returning pre-pooling token states H_tok [L_x, 384] and mask."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", max_length: int = 256):
        self.model_name = model_name
        self.max_length = max_length
        self._st_model = None

    def _ensure_loaded(self) -> None:
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name)
            self._st_model.eval()

    @torch.no_grad()
    def encode_task_tokens(
        self, task_text: str, device: Optional[torch.device] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return pre-pooling token hidden states [L_x, 384] and attention mask [L_x]."""
        self._ensure_loaded()
        assert self._st_model is not None
        tokenizer = self._st_model.tokenizer
        transformer = self._st_model[0].auto_model
        dev = device or next(transformer.parameters()).device
        encoded = tokenizer(
            task_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        encoded = {k: v.to(next(transformer.parameters()).device) for k, v in encoded.items()}
        outputs = transformer(**encoded)
        h_tok = outputs.last_hidden_state.squeeze(0).to(dev)  # [L_x, 384]
        m_x = encoded["attention_mask"].squeeze(0).float().to(dev)  # [L_x]
        return h_tok, m_x

    @torch.no_grad()
    def encode_role_descriptions(
        self, role_descriptions: Sequence[str], device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Encode role description texts -> [R, 384] frozen embeddings."""
        self._ensure_loaded()
        assert self._st_model is not None
        embs = self._st_model.encode(list(role_descriptions), convert_to_tensor=True)
        return embs.to(device) if device is not None else embs
