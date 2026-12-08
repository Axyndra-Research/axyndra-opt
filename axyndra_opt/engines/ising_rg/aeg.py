"""Q06-H002: Adaptive Emergent Geometry (AEG) — Direction 01.

Two strictly monotonic, full-GPU extensions to 4L-RG-v2:
  1. `AEGSelfGate`: Cost-aware online self-gating predictor that inspects domain/correlation
     telemetry (percolation fraction, inter-domain cut ratio, consecutive zero-gain calls,
     and empirical RG gain/s vs baseline solver gain/s). When modular structure is absent
     or expected gain fails to beat overhead, it aborts expensive macro-solves in <3 ms and
     permanently hands 100% of remaining wall-clock budget back to Pure AdaptPT / Pure dSB.
  2. `corr_cluster_domains_gpu` (`CorrCluster-RG`): Non-spatial correlation-based domain
     clustering using elite spin-spin agreement correlations + mutual top-k strong satisfied
     couplings (including 2-hop emergent links beyond direct lattice adjacency), while
     always contracting the EXACT original Hamiltonian (preserving exact FP64 monotonicity).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from axyndra_opt.engines.ising_rg.adaptive_pt import run_adaptive_pt_icm as run_native_cuda_pt_icm_unified
from axyndra_opt.engines.ising_rg.gpu_rg import (
    _ensure_gpu_csr_and_edges,
    absorb_smallest_connected_domains_gpu,
    connected_signature_domains_gpu,
    contract_sparse_graph_gpu,
    exact_fp64_sparse_score_gpu,
    macro_pt_solve_gpu,
    select_diverse_elites_gpu,
)
from axyndra_opt.engines.ising_rg.native_cuda import NativeCudaKernels
from axyndra_opt.engines.ising_rg.graph import SparseIsingGraph, exact_fp64_energy as exact_fp64_sparse_score
from axyndra_opt.engines.ising_rg.solvers import (
    _houdayer_icm_twin as _houdayer_icm_twin_csr,
    _greedy_coloring as greedy_graph_coloring_csr,
    sparse_dsb_burst,
    select_diverse_elites,
    sparse_1flip_polish,
)


@dataclass
class AEGSelfGate:
    """Cost-aware online self-gate tracking domain telemetry & empirical RG vs baseline velocity."""

    max_perc_abort: float = 0.65
    max_cut_frac_abort: float = 0.995  # Never blind-abort antiferromagnetic/MIS nonzero-field graphs before empirical probe!
    max_consec_zero: int = 2
    min_rel_velocity: float = 0.10
    enabled: bool = True

    disabled: bool = False
    disable_reason: str | None = None
    calls_total: int = 0
    calls_fast_aborted: int = 0
    calls_positive: int = 0
    consec_zero: int = 0
    total_rg_gain: float = 0.0
    total_rg_time: float = 0.0
    last_base_score: float | None = None
    last_base_time: float | None = None
    base_gain_ema: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)

    def should_skip_before_call(self) -> bool:
        return self.enabled and self.disabled

    def check_structural_abort(
        self,
        m: int,
        n: int,
        largest_dom_frac: float,
        inter_edge_frac: float,
        depth: int,
        has_field: bool = False,
    ) -> str | None:
        """Fast <1 ms structural check before spending macro-solve time."""
        if not self.enabled or depth > 0:
            return None
        if m <= 1 or m >= int(0.96 * n):
            return f"degenerate_m({m}/{n})"
        # Only enforce Z2 percolation cap on zero-field spin glasses; nonzero-field QUBOs (e.g. MIS)
        # naturally have a large background of unselected s_i = -1 spins while retaining modular pockets.
        if (not has_field) and largest_dom_frac > self.max_perc_abort:
            return f"percolated(max_frac={largest_dom_frac:.3f}>{self.max_perc_abort})"
        if inter_edge_frac > self.max_cut_frac_abort:
            return f"non_modular(inter_cut={inter_edge_frac:.3f}>{self.max_cut_frac_abort})"
        return None

    def record_call(
        self,
        now_s: float,
        pre_score: float,
        rg_gain: float,
        rg_dt: float,
        largest_dom_frac: float,
        inter_edge_frac: float,
        aborted_reason: str | None = None,
    ) -> None:
        self.calls_total += 1
        self.total_rg_time += max(1e-6, rg_dt)

        # Estimate baseline solver velocity between RG calls
        if self.last_base_score is not None and self.last_base_time is not None:
            dt_base = max(0.05, now_s - self.last_base_time - rg_dt)
            dg_base = max(0.0, pre_score - self.last_base_score)
            v_base = dg_base / dt_base
            self.base_gain_ema = 0.5 * self.base_gain_ema + 0.5 * v_base if self.calls_total > 2 else v_base
        self.last_base_score = pre_score + max(0.0, rg_gain)
        self.last_base_time = now_s

        if aborted_reason is not None:
            self.calls_fast_aborted += 1
            self.consec_zero += 1
        elif rg_gain > 1e-5:
            self.calls_positive += 1
            self.total_rg_gain += rg_gain
            self.consec_zero = 0
        else:
            self.consec_zero += 1

        self.history.append(
            {
                "call": self.calls_total,
                "t_s": round(now_s, 3),
                "rg_gain": round(rg_gain, 4),
                "rg_dt": round(rg_dt, 4),
                "perc": round(largest_dom_frac, 4),
                "inter_cut": round(inter_edge_frac, 4),
                "abort": aborted_reason,
            }
        )

        if not self.enabled or self.disabled:
            return

        # Gate triggers:
        # 1. Two consecutive zero-gain or fast-aborted calls
        if self.consec_zero >= self.max_consec_zero:
            self.disabled = True
            self.disable_reason = f"consec_zero={self.consec_zero}" + (
                f" ({aborted_reason})" if aborted_reason else ""
            )
            return

        # 2. After >= 2 calls, empirical RG velocity is far below active baseline velocity
        if self.calls_total >= 2 and self.base_gain_ema > 1e-3:
            v_rg = self.total_rg_gain / max(1e-4, self.total_rg_time)
            if v_rg < self.min_rel_velocity * self.base_gain_ema:
                self.disabled = True
                self.disable_reason = f"low_velocity(rg={v_rg:.2f}/s < {self.min_rel_velocity}*base={self.base_gain_ema:.2f}/s)"


@torch.no_grad()
def corr_cluster_domains_gpu(
    k: NativeCudaKernels,
    elite_gpu: torch.Tensor,  # (K, n) float32 on GPU, row 0 is best s*
    g: SparseIsingGraph,
    target_max_domains: int,
    *,
    k_aff: int = 3,
    use_two_hop: bool = True,
) -> tuple[torch.Tensor, int, int]:
    """Non-spatial correlation-based domain clustering (CorrCluster-RG).

    Builds a sparse emergent affinity graph from elite spin-spin agreement correlations
    C_{uv} = (1/K) sum_k r_{k,u} r_{k,v} and strong satisfied couplings J_{uv} s*_u s*_v > 0:
      - Dense regime (n <= 2048 and mean_deg > 28): computes exact GPU (n x n) satisfied
        coupling + elite correlation affinity matrix and keeps mutual top-k_aff strongest
        correlating partners per spin (breaking all-to-all SK / dense MIS percolation!).
      - Sparse non-geometric regime (e.g., high-rewiring expanders, MAX-3SAT): keeps only
        top-k_aff strongest satisfied direct/2-hop correlation-coherent couplings per spin
        so domains emerge along correlated spin backbones rather than uniform lattice hops.
    Returns canonical (dom_gpu[n] int64, m, used_k).
    """
    device = elite_gpu.device
    K_full, n = int(elite_gpu.shape[0]), int(elite_gpu.shape[1])
    _ensure_gpu_csr_and_edges(g, device)
    s0 = elite_gpu[0].contiguous()
    rel = (elite_gpu * s0.unsqueeze(0)).contiguous()
    if K_full > 1 and not bool(np.any(g.h_np != 0.0)):
        rs = rel[1:].sum(dim=1)
        fm = (rs < 0.0).to(rel.dtype) * (-2.0) + 1.0
        rel[1:] = rel[1:] * fm.unsqueeze(1)

    mean_deg = (2.0 * len(g.edges_u)) / max(1, n)

    if n <= 2048 and mean_deg > 28.0:
        # Dense non-spatial regime (SK, dense QOBLIB clique complements C500-9 / hamming10-4)
        # 1. Exact elite spin-spin agreement correlation matrix C in [-1, 1]
        C = (rel.T @ rel) / float(K_full)  # (n, n)
        C.fill_diagonal_(-10.0)
        # 2. Satisfied coupling energy matrix S_uv = max(0, J_uv s*_u s*_v)
        eu = g._edges_u_i64
        ev = g._edges_v_i64
        ew = g._edges_w_f64.to(torch.float32)
        sat = torch.clamp(ew * s0[eu] * s0[ev], min=0.0)
        sat_norm = sat / max(1e-6, float(sat.mean().item()) if sat.numel() > 0 else 1.0)
        S = torch.zeros((n, n), device=device, dtype=torch.float32)
        S[eu, ev] = sat_norm
        S[ev, eu] = sat_norm

        # Combined emergent affinity: strong elite correlation (C >= 0.6) reinforced by satisfied coupling
        # Allow non-adjacent correlated pairs (pure correlation term 0.35 * max(0, C - 0.5))!
        aff = torch.where(C >= 0.59, 0.35 * C + S * C, torch.full_like(C, -10.0))
        aff.fill_diagonal_(-10.0)

        kk = min(k_aff, n - 1)
        top_vals, top_idx = torch.topk(aff, k=kk, dim=1)
        # Keep only positive-affinity mutual/strong edges -> sparse affinity graph!
        valid = top_vals > 0.20
        src = torch.arange(n, device=device, dtype=torch.long).unsqueeze(1).expand_as(top_idx)[valid]
        dst = top_idx[valid]
        if src.numel() == 0:
            return torch.arange(n, device=device, dtype=torch.long), n, K_full

        # Keep mutual edges (u in top-k(v) AND v in top-k(u)) for tight non-percolating clusters!
        adj_mask = torch.zeros((n, n), device=device, dtype=torch.bool)
        adj_mask[src, dst] = True
        mut = adj_mask & adj_mask.T
        mu, mv = torch.nonzero(torch.triu(mut, diagonal=1), as_tuple=True)
        if mu.numel() < max(4, n // 16):
            # Relax to directed union of top-1 strongest partner if mutual set too sparse
            v1 = top_vals[:, 0] > 0.20
            mu = torch.arange(n, device=device, dtype=torch.long)[v1]
            mv = top_idx[v1, 0]
        if mu.numel() == 0:
            return torch.arange(n, device=device, dtype=torch.long), n, K_full

        # Run union-find via GPU Shiloach-Vishkin on this sparse emergent affinity graph!
        aff_u = mu.detach().cpu().numpy().astype(np.int64)
        aff_v = mv.detach().cpu().numpy().astype(np.int64)
        aff_w = np.ones(len(aff_u), dtype=np.float32)
        aff_g = SparseIsingGraph.from_undirected_edges(n, aff_u, aff_v, aff_w)
        dom_gpu, m, used_k = connected_signature_domains_gpu(
            k, elite_gpu, aff_g, target_max_domains=target_max_domains,
            rigid_theta=None, anti_percolation=True, max_domain_frac=0.20,
        )
        return dom_gpu, m, used_k

    # Sparse non-geometric regime (expanders, rewired lattices, MAX-3SAT):
    # Filter to satisfied edges weighted by elite correlation C_uv, optionally adding
    # correlation-coherent 2-hop emergent links when direct satisfied backbone fragments.
    eu = g._edges_u_i64
    ev = g._edges_v_i64
    ew = g._edges_w_f64.to(torch.float32)
    sat = ew * s0[eu] * s0[ev]
    corr_e = (rel[:, eu] * rel[:, ev]).mean(dim=0)  # in [-1, 1]
    keep = (sat > 0.25 * float(g._mean_abs_w)) & (corr_e >= 0.60)
    if int(keep.sum().item()) < max(4, n // 8):
        keep = (sat > 0.0) & (corr_e >= 0.60)

    ku = eu[keep]
    kv = ev[keep]
    if use_two_hop and n <= 8192 and ku.numel() > 0:
        # Add sparse 2-hop emergent correlation links between vertices sharing a frustrated/strong hub
        # with identical full-elite signature!
        # Compute signature hash for fast exact match
        weights_pow = (2 ** torch.arange(K_full - 1, device=device, dtype=torch.int64)).unsqueeze(1)
        sig_bits = (rel[1:] < 0.0).to(torch.int64)
        sig_id = (sig_bits * weights_pow).sum(dim=0) if K_full > 1 else torch.zeros(n, device=device, dtype=torch.int64)
        # For each undirected edge (u, v), sample up to 1 2-hop bridge per vertex via CSR
        indptr = g._indptr_i32
        indices = g._indices_i32
        deg = indptr[1:] - indptr[:-1]
        has_2 = deg >= 2
        if has_2.any():
            hubs = torch.nonzero(has_2, as_tuple=False).squeeze(-1)
            n1 = indices[indptr[hubs]].to(torch.long)
            n2 = indices[indptr[hubs] + 1].to(torch.long)
            same_sig = (sig_id[n1] == sig_id[n2]) & (n1 != n2)
            if same_sig.any():
                ku = torch.cat([ku, n1[same_sig]])
                kv = torch.cat([kv, n2[same_sig]])

    if ku.numel() == 0:
        return torch.arange(n, device=device, dtype=torch.long), n, K_full

    # Deduplicate undirected edges
    a = torch.minimum(ku, kv)
    b = torch.maximum(ku, kv)
    keys = a * n + b
    uniq = torch.unique(keys)
    au = (uniq // n).detach().cpu().numpy().astype(np.int64)
    av = (uniq % n).detach().cpu().numpy().astype(np.int64)
    aff_g = SparseIsingGraph.from_undirected_edges(n, au, av, np.ones(len(au), dtype=np.float32))
    dom_gpu, m, used_k = connected_signature_domains_gpu(
        k, elite_gpu, aff_g, target_max_domains=target_max_domains,
        rigid_theta=None, anti_percolation=True, max_domain_frac=0.25,
    )
    return dom_gpu, m, used_k


@torch.no_grad()
def aeg_rg_solve_gpu(
    k: NativeCudaKernels,
    elite_in: np.ndarray | torch.Tensor,
    g: SparseIsingGraph,
    device: torch.device,
    seed: int,
    *,
    gate: AEGSelfGate | None = None,
    now_s: float = 0.0,
    use_corr_cluster: bool = False,
    depth: int = 0,
    max_depth: int = 3,
    direct_solve_max_m: int = 384,
    mv_mode: str = "csr",
    return_gpu: bool = False,
    rigid_theta: float | None = 0.25,
    anti_percolation: bool = True,
    max_domain_frac: float = 0.25,
    use_macro_pt: bool = True,
    macro_pt_max_m: int = 512,
    macro_pt_sweeps: int = 180,
) -> tuple[np.ndarray | torch.Tensor, float, dict[str, Any]]:
    """Adaptive Emergent Geometry (AEG) RG solver with fast structural bailout & correlation clustering."""
    t_call0 = time.perf_counter()
    if isinstance(elite_in, torch.Tensor):
        elite_gpu = elite_in.to(device=device, dtype=torch.float32).contiguous()
    else:
        elite_gpu = torch.tensor(elite_in, device=device, dtype=torch.float32).contiguous()

    s0_gpu = elite_gpu[0]
    base_fp64 = exact_fp64_sparse_score_gpu(s0_gpu, g)

    if depth == 0 and gate is not None and gate.should_skip_before_call():
        out_s = s0_gpu.clone() if return_gpu else s0_gpu.detach().cpu().numpy().copy()
        return out_s, base_fp64, {"mode": "self_gated_skip", "gain": 0.0}

    if depth >= max_depth:
        cap = direct_solve_max_m
    elif anti_percolation:
        cap = max(direct_solve_max_m * 6, min(32768, max(2048, g.n // 6)))
    else:
        cap = max(direct_solve_max_m * 6, 2048)

    if use_corr_cluster and depth == 0:
        dom_gpu, m, used_k = corr_cluster_domains_gpu(k, elite_gpu, g, target_max_domains=cap)
    else:
        dom_gpu, m, used_k = connected_signature_domains_gpu(
            k, elite_gpu, g, target_max_domains=cap,
            rigid_theta=rigid_theta, anti_percolation=anti_percolation, max_domain_frac=max_domain_frac,
        )
    if m > cap:
        dom_gpu, m = absorb_smallest_connected_domains_gpu(k, dom_gpu, m, g, cap)

    # Telemetry: largest domain percolation ratio & inter-domain cut fraction
    largest_dom_frac = float(torch.bincount(dom_gpu, minlength=max(1, m)).max().item()) / float(g.n)
    _, _, eu, ev, _, _ = _ensure_gpu_csr_and_edges(g, device)
    inter_edge_frac = float((dom_gpu[eu] != dom_gpu[ev]).to(torch.float32).mean().item()) if eu.numel() > 0 else 1.0

    # Fast structural bailout (< 3 ms) when domain partition has no modular separation!
    has_field = bool(np.any(g.h_np != 0.0))
    abort_reason = gate.check_structural_abort(m, g.n, largest_dom_frac, inter_edge_frac, depth, has_field=has_field) if gate is not None else None
    if abort_reason is not None or m <= 1 or m >= g.n:
        dt = time.perf_counter() - t_call0
        if depth == 0 and gate is not None:
            gate.record_call(now_s, base_fp64, 0.0, dt, largest_dom_frac, inter_edge_frac, aborted_reason=abort_reason or "trivial")
        out_s = s0_gpu.clone() if return_gpu else s0_gpu.detach().cpu().numpy().copy()
        return out_s, base_fp64, {
            "depth": depth,
            "m": m,
            "mode": "fast_abort" if abort_reason else "trivial",
            "abort_reason": abort_reason,
            "largest_dom_frac": round(largest_dom_frac, 5),
            "inter_edge_frac": round(inter_edge_frac, 5),
            "gain": 0.0,
        }

    # Exact FP64 contraction on the ORIGINAL Hamiltonian (guarantees Proposition 1 monotonicity!)
    macro_g, intra_e = contract_sparse_graph_gpu(s0_gpu, dom_gpu, m, g)
    macro_g.to_device(device)
    levels_trace = [m]

    if m <= 16:
        J_m = torch.zeros((m, m), device=device, dtype=torch.float32)
        if len(macro_g.edges_u) > 0:
            u_t = torch.tensor(macro_g.edges_u, device=device, dtype=torch.long)
            v_t = torch.tensor(macro_g.edges_v, device=device, dtype=torch.long)
            w_t = torch.tensor(macro_g.edges_w, device=device, dtype=torch.float32)
            J_m[u_t, v_t] = w_t
            J_m[v_t, u_t] = w_t
        h_m = macro_g.h_gpu
        total = 1 << m
        shifts = torch.arange(m - 1, -1, -1, device=device, dtype=torch.long)
        best_tau_gpu = torch.ones(m, device=device, dtype=torch.float32)
        best_macro = base_fp64 - intra_e
        for start in range(0, total, min(total, 8192)):
            end = min(total, start + 8192)
            idx = torch.arange(start, end, device=device, dtype=torch.long)
            taus = 2.0 * (((idx.unsqueeze(1) >> shifts.unsqueeze(0)) & 1).to(torch.float32)) - 1.0
            scs = 0.5 * (taus * (taus @ J_m)).sum(dim=1) + (taus @ h_m)
            v_max, loc = scs.max(dim=0)
            if float(v_max.item()) > best_macro:
                best_macro = float(v_max.item())
                best_tau_gpu = taus[int(loc.item())].clone()
        mode = "exact_2^m"
    else:
        gen = torch.Generator(device=device).manual_seed(seed)
        B_m = 64 if m <= direct_solve_max_m else 96
        steps_m = 160 if m <= direct_solve_max_m else 240
        xm = torch.rand((B_m, m), generator=gen, device=device, dtype=torch.float32) * 0.2 - 0.1
        ym = torch.rand((B_m, m), generator=gen, device=device, dtype=torch.float32) * 0.2 - 0.1
        xm[0] = 0.9
        ym[0] = 0.0
        _, _, bs_m, bsc_m = sparse_dsb_burst(macro_g, xm, ym, steps=steps_m, mv_mode=mv_mode)

        tau_ones = torch.ones((1, m), device=device, dtype=torch.float32)
        _, tidx = torch.topk(bsc_m, k=min(12, B_m))
        cand_list = [tau_ones, bs_m[tidx]]
        mode = "macro_sparse_dsb"

        if use_macro_pt and m <= macro_pt_max_m:
            pt_s, pt_e = macro_pt_solve_gpu(
                k, macro_g, device, seed=seed + 7919, n_temps=32, sweeps=macro_pt_sweeps, use_icm=True
            )
            _, pt_idx = torch.topk(pt_e, k=min(12, int(pt_s.shape[0])))
            cand_list.append(pt_s[pt_idx])
            mode = "macro_dsb_pt_icm"

        cands = torch.cat(cand_list, dim=0)
        p_m, psc_m = sparse_1flip_polish(cands, macro_g, max_passes=25, mv_mode=mv_mode)
        p_m_np = p_m.detach().cpu().numpy()
        psc_m_np = psc_m.detach().cpu().numpy()
        best_idx = int(np.argmax(psc_m_np))
        best_tau_gpu = p_m[best_idx].clone()
        best_macro_fp64 = exact_fp64_sparse_score(p_m_np[best_idx], macro_g)

        if m > direct_solve_max_m and depth < max_depth:
            sub_elites = select_diverse_elites(p_m_np, psc_m_np, k_elite=5, min_hamming_frac=0.02)
            if sub_elites.shape[0] >= 2:
                rec_tau_gpu, rec_fp64, rec_info = aeg_rg_solve_gpu(
                    k, sub_elites, macro_g, device, seed=seed + 37 * (depth + 1),
                    gate=None, use_corr_cluster=False,
                    depth=depth + 1, max_depth=max_depth, direct_solve_max_m=direct_solve_max_m,
                    mv_mode=mv_mode, return_gpu=True, rigid_theta=rigid_theta,
                    anti_percolation=anti_percolation, max_domain_frac=max_domain_frac,
                    use_macro_pt=use_macro_pt, macro_pt_max_m=macro_pt_max_m, macro_pt_sweeps=macro_pt_sweeps,
                )
                levels_trace.extend(rec_info.get("levels", []))
                if rec_fp64 > best_macro_fp64 + 1e-6:
                    best_tau_gpu = rec_tau_gpu
                    best_macro_fp64 = rec_fp64
                    mode = f"aeg_depth_{depth + 1}"

    s_lifted_gpu = (s0_gpu * best_tau_gpu[dom_gpu]).contiguous()
    pol_t, _ = sparse_1flip_polish(s_lifted_gpu.unsqueeze(0), g, max_passes=12, mv_mode=mv_mode)
    final_gpu = pol_t[0]
    final_fp64 = exact_fp64_sparse_score_gpu(final_gpu, g)
    gain = max(0.0, final_fp64 - base_fp64)
    dt = time.perf_counter() - t_call0

    if depth == 0 and gate is not None:
        gate.record_call(now_s, base_fp64, gain, dt, largest_dom_frac, inter_edge_frac, aborted_reason=None)

    if final_fp64 < base_fp64:
        out_s = s0_gpu.clone() if return_gpu else s0_gpu.detach().cpu().numpy().copy()
        return out_s, base_fp64, {
            "depth": depth, "m": m, "used_k": used_k, "mode": "guard_revert",
            "levels": levels_trace, "largest_dom_frac": round(largest_dom_frac, 5),
            "inter_edge_frac": round(inter_edge_frac, 5), "gain": 0.0,
        }

    out_s = final_gpu.clone() if return_gpu else final_gpu.detach().cpu().numpy().copy()
    return out_s, final_fp64, {
        "depth": depth, "m": m, "used_k": used_k, "mode": mode,
        "levels": levels_trace, "largest_dom_frac": round(largest_dom_frac, 5),
        "inter_edge_frac": round(inter_edge_frac, 5), "gain": round(gain, 4),
    }


def make_aeg_pt_rg_solver(
    k: NativeCudaKernels,
    gate: AEGSelfGate,
    t0_ref: list[float],
    **fixed_kwargs: Any,
):
    """Drop-in AEG rg_solver for `run_native_cuda_pt_icm_unified` with online self-gating."""
    def _solver(elite_np, g, device, seed, **kwargs):
        merged = {**kwargs, **fixed_kwargs}
        now_s = time.perf_counter() - t0_ref[0]
        return aeg_rg_solve_gpu(k, elite_np, g, device, seed, gate=gate, now_s=now_s, **merged)
    return _solver


@torch.no_grad()
def run_aeg_dsb_gpu(
    k: NativeCudaKernels,
    g: SparseIsingGraph,
    device: torch.device,
    budget_s: float,
    seed: int,
    *,
    gate_enabled: bool = True,
    use_corr_cluster: bool = False,
    batch: int = 64,
    ramp_steps: int = 1200,
    rigid_theta: float | None = 0.25,
    anti_percolation: bool = True,
    use_macro_pt: bool = True,
    macro_pt_max_m: int = 512,
    macro_pt_sweeps: int = 180,
    return_best_spin: bool = False,
) -> dict[str, Any]:
    """End-to-end 100%-GPU Native CUDA dSB + Adaptive Emergent Geometry (AEG) with cost-aware self-gate."""
    g.to_device(device)
    indptr_i32, indices_i32, _, _, _, _ = _ensure_gpu_csr_and_edges(g, device)
    weights_f32 = g._weights_f32
    h_f32 = g._h_f32
    use_csr_h = (g.max_deg > 256) or bool(np.any(g.h_np != 0.0))

    n = g.n
    gen = torch.Generator(device=device).manual_seed(seed)
    c0 = 0.5 / max(1e-6, g.frobenius_norm / math.sqrt(max(1, n)))

    if not use_csr_h:
        ni32 = g.nbr_idx_gpu.to(torch.int32).contiguous()
        nw32 = g.nbr_w_gpu.to(torch.float32).contiguous()
    else:
        ni32 = nw32 = None

    x_nB = torch.empty((n, batch), device=device, dtype=torch.float32)
    y_nB = torch.empty((n, batch), device=device, dtype=torch.float32)
    s_in_nB = torch.empty((n, batch), device=device, dtype=torch.float32)
    s_out_nB = torch.empty((n, batch), device=device, dtype=torch.float32)
    energies_B = torch.empty(batch, device=device, dtype=torch.float32)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    gate = AEGSelfGate(enabled=gate_enabled)
    best_score = -1e30
    best_spin_gpu: torch.Tensor | None = None
    pool_spins_gpu: torch.Tensor | None = None
    pool_scores: list[float] = []
    max_pool = 24
    ramps = 0
    rg_calls = 0
    rg_gains = 0
    rg_time_s = 0.0

    while True:
        ramps += 1
        x_nB.uniform_(-0.1, 0.1, generator=gen)
        y_nB.uniform_(-0.1, 0.1, generator=gen)
        s_in_nB.copy_(torch.where(x_nB >= 0.0, 1.0, -1.0))

        for st in range(ramp_steps):
            one_minus_at = 1.0 - float(st) / float(ramp_steps)
            if use_csr_h:
                k.sparse_dsb_step_csr_h(x_nB, y_nB, s_in_nB, s_out_nB, indptr_i32, indices_i32, weights_f32, h_f32, one_minus_at, c0)
            else:
                k.sparse_dsb_step(x_nB, y_nB, s_in_nB, s_out_nB, ni32, nw32, one_minus_at, c0)
            s_in_nB, s_out_nB = s_out_nB, s_in_nB
            if (st & 255) == 255 and (time.perf_counter() - t0) >= budget_s:
                break

        if use_csr_h:
            k.sparse_energy_csr_h(s_in_nB, indptr_i32, indices_i32, weights_f32, h_f32, energies_B)
        else:
            k.sparse_energy(s_in_nB, ni32, nw32, energies_B)

        _, top_cols = torch.topk(energies_B, k=min(8, batch))
        cand_Bn = s_in_nB[:, top_cols].T.contiguous()
        pol_Bn, _ = sparse_1flip_polish(cand_Bn, g, max_passes=20, mv_mode="csr")

        new_spins = []
        new_scores = []
        for i in range(int(pol_Bn.shape[0])):
            sp = pol_Bn[i]
            sc = exact_fp64_sparse_score_gpu(sp, g)
            new_spins.append(sp)
            new_scores.append(sc)
            if sc > best_score:
                best_score = sc
                best_spin_gpu = sp.clone()

        new_stack = torch.stack(new_spins, dim=0)
        if pool_spins_gpu is None:
            pool_spins_gpu = new_stack
            pool_scores = list(new_scores)
        else:
            pool_spins_gpu = torch.cat([pool_spins_gpu, new_stack], dim=0)
            pool_scores.extend(new_scores)
        if len(pool_scores) > max_pool:
            oi = np.argsort(pool_scores)[::-1][:max_pool]
            pool_spins_gpu = pool_spins_gpu[torch.tensor(oi.copy(), device=device, dtype=torch.long)].contiguous()
            pool_scores = [pool_scores[int(idx)] for idx in oi]

        now_s = time.perf_counter() - t0
        if (not gate.should_skip_before_call()) and now_s < budget_s - 0.25 and len(pool_scores) >= 4:
            t_rg0 = time.perf_counter()
            sc_arr = np.array(pool_scores, dtype=np.float64)
            elites_gpu = select_diverse_elites_gpu(pool_spins_gpu, sc_arr, k_elite=5, min_hamming_frac=0.03)
            if int(elites_gpu.shape[0]) >= 2:
                rg_calls += 1
                before = best_score
                s_new_gpu, sc_new, _ = aeg_rg_solve_gpu(
                    k, elites_gpu, g, device, seed=seed + rg_calls * 197,
                    gate=gate, now_s=now_s, use_corr_cluster=use_corr_cluster,
                    depth=0, max_depth=3, direct_solve_max_m=384, mv_mode="csr",
                    return_gpu=True, rigid_theta=rigid_theta, anti_percolation=anti_percolation,
                    use_macro_pt=use_macro_pt, macro_pt_max_m=macro_pt_max_m, macro_pt_sweeps=macro_pt_sweeps,
                )
                if sc_new > before + 1e-5:
                    rg_gains += 1
                    best_score = sc_new
                    best_spin_gpu = s_new_gpu.clone()
                    pool_spins_gpu = torch.cat([s_new_gpu.unsqueeze(0), pool_spins_gpu[: max_pool - 1]], dim=0)
                    pool_scores = [sc_new] + pool_scores[: max_pool - 1]
            rg_time_s += time.perf_counter() - t_rg0

        torch.cuda.synchronize(device)
        if time.perf_counter() - t0 >= budget_s:
            break

    torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    out: dict[str, Any] = {
        "method": "aeg_corr_dsb" if use_corr_cluster else "aeg_dsb",
        "best_fp64": exact_fp64_sparse_score_gpu(best_spin_gpu, g) if best_spin_gpu is not None else -1e30,
        "wall_s": round(wall, 3),
        "ramps": ramps,
        "rg_calls": rg_calls,
        "rg_gains": rg_gains,
        "rg_time_s": round(rg_time_s, 3),
        "gate_disabled": gate.disabled,
        "gate_reason": gate.disable_reason,
        "fast_aborts": gate.calls_fast_aborted,
        "peak_vram_mib": round(peak_vram_mib, 1),
    }
    if return_best_spin and best_spin_gpu is not None:
        out["best_spin"] = best_spin_gpu.detach().cpu().numpy().copy()
    return out


def run_aeg_pt_icm_gpu(
    k: NativeCudaKernels,
    g: SparseIsingGraph,
    device: torch.device,
    budget_s: float,
    seed: int,
    *,
    gate_enabled: bool = True,
    use_corr_cluster: bool = False,
    n_temps: int = 64,
    beta_scale_mode: str = "mean",
    final_polish_passes: int = 200,
    rg_interval_s: float = 1.2,
    rigid_theta: float | None = 0.25,
    return_best_spin: bool = False,
) -> dict[str, Any]:
    """End-to-end Native CUDA AdaptPT+ICM + Adaptive Emergent Geometry (AEG) with cost-aware self-gate."""
    gate = AEGSelfGate(enabled=gate_enabled)
    t0_ref = [time.perf_counter()]
    aeg_solver = make_aeg_pt_rg_solver(
        k, gate, t0_ref,
        use_corr_cluster=use_corr_cluster,
        rigid_theta=rigid_theta,
        anti_percolation=True,
        use_macro_pt=True,
        macro_pt_max_m=512,
        macro_pt_sweeps=180,
    )
    res = run_native_cuda_pt_icm_unified(
        k, g, device, budget_s=budget_s, seed=seed,
        n_temps=n_temps, adaptive_beta=True, use_4lrg=True,
        rg_interval_s=rg_interval_s, rg_solver=aeg_solver,
        rg_should_skip=gate.should_skip_before_call,
        beta_scale_mode=beta_scale_mode, final_polish_passes=final_polish_passes,
        return_best_spin=return_best_spin,
    )
    res["method"] = "aeg_corr_pt_icm" if use_corr_cluster else "aeg_pt_icm"
    res["gate_disabled"] = gate.disabled
    res["gate_reason"] = gate.disable_reason
    res["fast_aborts"] = gate.calls_fast_aborted
    res["gate_history"] = gate.history
    return res
