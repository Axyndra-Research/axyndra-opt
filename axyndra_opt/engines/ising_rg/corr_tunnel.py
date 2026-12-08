"""Q06-H006: 100%-GPU Correlation-Core, Frustrated-Hub Bridging, & Frustration-Gated Q-Tunnel RG.

Three causally separable, strictly FP64-monotonic GPU extensions to 4L-RG-v2 (zero CPU CSR rebuild):
  1. `corr_backbone_domains_gpu` (`CorrCore-RG`):
     - Uses up to K=9 diverse elites and computes continuous full-ensemble edge correlation
       C_uv = (1/K) sum_k r_{k,u} r_{k,v} in [-1, 1] directly on GPU CSR entries.
     - Adapts smoothly down a correlation threshold ladder tau in [0.95, 0.85, 0.75, 0.65, 0.55]
       over rigidly satisfied bonds (J_uv s*_u s*_v > theta * mean(|J|)) with anti-percolation
       (`max_domain_frac <= 0.25`), eliminating v2's discrete K->2 expander percolation cliff
       AND eliminating Wave 1 CorrCluster's slow CPU CSR-rebuild overhead.
  2. `add_frustrated_hub_bridges_gpu` (`CorrBridge-RG`):
     - Identifies frustrated hubs h (local satisfaction ratio phi(h) < 0.50) and checks up to
       4 neighbor pairs per hub directly on GPU. Pairs with strong elite correlation
       (C_{u,v} >= tau_bridge) are hooked via pure-GPU Shiloach-Vishkin union-find with an
       anti-percolation size guard, letting domains bridge across frustrated expander/SAT/MIS hubs.
  3. `frustration_gated_dilate_gpu` (`CorrTunnel-RG`):
     - Computes each vertex's exact local satisfaction ratio phi(v) in [-1, 1] in s0 on GPU.
     - Dilates flipped macro-domain sets F by 1-2 hops ONLY into adjacent frustrated boundary
       spins (phi(v) < frust_phi_crit). Skips dilation completely (0 ms overhead) when boundary
       spins are rigidly satisfied (thin walls), while co-tunneling thick frustrated barrier shells.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

from axyndra_opt.engines.ising_rg.adaptive_pt import run_adaptive_pt_icm as run_native_cuda_pt_icm_unified
from axyndra_opt.engines.ising_rg.aeg import AEGSelfGate
from axyndra_opt.engines.ising_rg.gpu_rg import (
    _ensure_gpu_csr_and_edges,
    absorb_smallest_connected_domains_gpu,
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


def _ensure_csr_row_idx(g: SparseIsingGraph, device: torch.device) -> torch.Tensor:
    """Lazily cache CSR row index `row_idx_i64` (length nnz) on GPU for vectorized CSR edge ops."""
    indptr_i32, _, _, _, _, _ = _ensure_gpu_csr_and_edges(g, device)
    if getattr(g, "_csr_row_device", None) != device:
        deg = (indptr_i32[1:] - indptr_i32[:-1]).to(torch.long)
        g._csr_row_i64 = torch.repeat_interleave(
            torch.arange(g.n, device=device, dtype=torch.long), deg
        ).contiguous()
        g._csr_col_i64 = g._indices_i32.to(torch.long).contiguous()
        g._csr_row_device = device
    return g._csr_row_i64


@torch.no_grad()
def compute_local_satisfaction_gpu(s0_gpu: torch.Tensor, g: SparseIsingGraph) -> torch.Tensor:
    """Exact O(|E|) GPU local satisfaction ratio phi(v) in [-1, 1] for every vertex v."""
    device = s0_gpu.device
    row = _ensure_csr_row_idx(g, device)
    col = g._csr_col_i64
    w = g._weights_f32
    h = g._h_f32

    edge_sat = w * s0_gpu[row] * s0_gpu[col]
    edge_abs = w.abs()

    num = (h * s0_gpu).clone()
    den = h.abs().clone()
    if row.numel() > 0:
        num.scatter_add_(0, row, edge_sat)
        den.scatter_add_(0, row, edge_abs)
    return num / (den + 1e-6)


@torch.no_grad()
def _gpu_edgelist_union_find(
    n: int,
    eu: torch.Tensor,  # (M,) int64
    ev: torch.Tensor,  # (M,) int64
    parent_init: torch.Tensor | None = None,
    max_iters: int = 24,
) -> torch.Tensor:
    """100%-GPU lock-free Shiloach-Vishkin union-find on arbitrary edge lists (zero CPU copy!)."""
    device = eu.device
    parent = (
        parent_init.to(torch.long).clone()
        if parent_init is not None
        else torch.arange(n, device=device, dtype=torch.long)
    )
    if eu.numel() == 0:
        return parent

    for _ in range(max_iters):
        pu = parent[eu]
        pv = parent[ev]
        diff = pu != pv
        if not diff.any():
            break
        pu_d = pu[diff]
        pv_d = pv[diff]
        hi = torch.maximum(pu_d, pv_d)
        lo = torch.minimum(pu_d, pv_d)
        parent.scatter_reduce_(0, hi, lo, reduce="amin", include_self=True)
        # Full pointer-jumping compression (log2(n) <= 20 -> 5 steps covers depth 32 per hook)
        for _ in range(4):
            nxt = parent[parent]
            if torch.equal(nxt, parent):
                break
            parent = nxt
    # Final full compression to canonical roots
    for _ in range(16):
        nxt = parent[parent]
        if torch.equal(nxt, parent):
            break
        parent = nxt
    return parent


@torch.no_grad()
def corr_backbone_domains_gpu(
    k: NativeCudaKernels,
    elite_gpu: torch.Tensor,  # (K, n) float32 on GPU
    g: SparseIsingGraph,
    target_max_domains: int,
    *,
    rigid_theta: float = 0.25,
    corr_ladder: tuple[float, ...] = (0.95, 0.85, 0.75, 0.65, 0.55),
    anti_percolation: bool = True,
    max_domain_frac: float = 0.25,
    use_hub_bridges: bool = False,
    bridge_tau: float = 0.85,
    bridge_phi_crit: float = 0.50,
) -> tuple[torch.Tensor, int, float, int]:
    """100%-GPU continuous full-ensemble correlation backbone + optional 2-hop frustrated-hub bridges.

    Returns (dom_gpu[n] int64, m, used_tau, n_bridges_added).
    """
    device = elite_gpu.device
    K_full, n = int(elite_gpu.shape[0]), int(elite_gpu.shape[1])
    indptr_i32, indices_i32, eu, ev, ew64, _ = _ensure_gpu_csr_and_edges(g, device)
    row_csr = _ensure_csr_row_idx(g, device)
    col_csr = g._csr_col_i64
    weights_f32 = g._weights_f32

    s0 = elite_gpu[0].contiguous()
    rel = (elite_gpu * s0.unsqueeze(0)).contiguous()
    has_field = bool(np.any(g.h_np != 0.0))
    if K_full > 1 and not has_field:
        rs = rel[1:].sum(dim=1)
        fm = (rs < 0.0).to(rel.dtype) * (-2.0) + 1.0
        rel[1:] = rel[1:] * fm.unsqueeze(1)

    # Precompute full-ensemble correlation & satisfaction on CSR edges ONCE (<0.2 ms)
    sat_csr = weights_f32 * s0[row_csr] * s0[col_csr]
    corr_csr = (rel[:, row_csr] * rel[:, col_csr]).mean(dim=0)  # in [-1, 1]
    sat_thresh = float(rigid_theta) * float(g._mean_abs_w)
    rigid_mask = sat_csr > sat_thresh
    if int(rigid_mask.sum().item()) < max(4, n // 8):
        rigid_mask = sat_csr > 0.0

    # Prepare zero signature array so cc_hook_rigid_csr hooks purely on masked eff_w > 0!
    zero_sig = torch.zeros(n, device=device, dtype=torch.int32)
    parent = torch.empty(n, device=device, dtype=torch.int32)
    changed = torch.zeros(1, device=device, dtype=torch.int32)

    # Smooth correlation threshold ladder (highest consensus first -> stop before percolation!)
    best_dom = torch.arange(n, device=device, dtype=torch.long)
    best_m = n
    best_tau = corr_ladder[0]
    best_parent_i64: torch.Tensor | None = None
    prev_non_perc: tuple[torch.Tensor, int, float, torch.Tensor] | None = None

    for tau in corr_ladder:
        active = rigid_mask & (corr_csr >= float(tau))
        if not active.any():
            continue
        eff_w = torch.where(active, weights_f32, torch.zeros_like(weights_f32))
        parent.copy_(torch.arange(n, device=device, dtype=torch.int32))
        for _ in range(64):
            changed.zero_()
            k.cc_hook_rigid_csr(indptr_i32, indices_i32, eff_w, s0, zero_sig, parent, changed, n, 1e-7)
            k.cc_compress(parent, n)
            if int(changed.item()) == 0:
                break
        uniq_roots, inv = torch.unique(parent, return_inverse=True)
        cur_m = int(uniq_roots.numel())
        cur_dom = inv.to(torch.long)
        cur_max_frac = float(torch.bincount(cur_dom, minlength=max(1, cur_m)).max().item()) / float(max(1, n))
        is_perc = anti_percolation and (not has_field) and (cur_max_frac > max_domain_frac)

        if not is_perc:
            prev_non_perc = (cur_dom, cur_m, tau, parent.to(torch.long).clone())
            best_dom, best_m, best_tau, best_parent_i64 = prev_non_perc
            if cur_m <= target_max_domains:
                break
        else:
            if prev_non_perc is not None:
                best_dom, best_m, best_tau, best_parent_i64 = prev_non_perc
                break
            best_dom, best_m, best_tau, best_parent_i64 = cur_dom, cur_m, tau, parent.to(torch.long).clone()
            if cur_m <= target_max_domains:
                break

    # Optional Component 2: 100%-GPU 2-hop emergent correlation bridges across frustrated hubs!
    n_bridges = 0
    if use_hub_bridges and best_parent_i64 is not None and K_full >= 3:
        phi = compute_local_satisfaction_gpu(s0, g)
        deg = indptr_i32[1:] - indptr_i32[:-1]
        frust_hubs = torch.nonzero((phi < bridge_phi_crit) & (deg >= 2), as_tuple=False).squeeze(-1)
        if frust_hubs.numel() > 0:
            base_off = indptr_i32[frust_hubs].to(torch.long)
            d_hub = deg[frust_hubs].to(torch.long)
            # Sample up to 3 neighbor pairs per frustrated hub: (0,1), (1,2), (0,2)
            bu_parts, bv_parts = [], []
            n0 = indices_i32[base_off].to(torch.long)
            n1 = indices_i32[base_off + 1].to(torch.long)
            bu_parts.append(n0)
            bv_parts.append(n1)
            has3 = d_hub >= 3
            if has3.any():
                b3 = base_off[has3]
                m0 = indices_i32[b3].to(torch.long)
                m1 = indices_i32[b3 + 1].to(torch.long)
                m2 = indices_i32[b3 + 2].to(torch.long)
                bu_parts.extend([m1, m0])
                bv_parts.extend([m2, m2])
            bu = torch.cat(bu_parts)
            bv = torch.cat(bv_parts)
            # Keep pairs in DIFFERENT current domains with high full-ensemble correlation!
            diff_dom = (best_parent_i64[bu] != best_parent_i64[bv]) & (bu != bv)
            if diff_dom.any():
                bu = bu[diff_dom]
                bv = bv[diff_dom]
                c_pair = (rel[:, bu] * rel[:, bv]).mean(dim=0)
                strong = c_pair >= float(bridge_tau)
                if strong.any():
                    bu_s = bu[strong]
                    bv_s = bv[strong]
                    new_parent = _gpu_edgelist_union_find(n, bu_s, bv_s, parent_init=best_parent_i64)
                    uniq2, inv2 = torch.unique(new_parent, return_inverse=True)
                    m2_cnt = int(uniq2.numel())
                    dom2 = inv2.to(torch.long)
                    max_f2 = float(torch.bincount(dom2, minlength=max(1, m2_cnt)).max().item()) / float(max(1, n))
                    # Anti-percolation acceptance guard: accept bridges only if they don't percolate!
                    if has_field or (not anti_percolation) or (max_f2 <= max_domain_frac):
                        best_dom = dom2
                        best_m = m2_cnt
                        n_bridges = int(bu_s.numel())

    return best_dom, best_m, best_tau, n_bridges


@torch.no_grad()
def frustration_gated_dilate_gpu(
    s0_gpu: torch.Tensor,
    s_macro_gpu: torch.Tensor,
    elite_gpu: torch.Tensor,
    g: SparseIsingGraph,
    phi_gpu: torch.Tensor,
    *,
    frust_phi_crit: float = 0.45,
) -> tuple[torch.Tensor | None, int]:
    """Build frustration-gated 1-hop & 2-hop overlapping boundary dilations on GPU.

    Returns (cand_tensor[C, n] or None if no frustrated boundary exists, n_frust_boundary_added).
    Never disturbs rigid/unfrustrated interfaces (phi >= frust_phi_crit) -> 0 ms wasted overhead!
    """
    device = s0_gpu.device
    row = _ensure_csr_row_idx(g, device)
    col = g._csr_col_i64
    n = g.n

    diff_mask = s_macro_gpu != s0_gpu
    if not diff_mask.any() and int(elite_gpu.shape[0]) >= 2:
        diff_mask = elite_gpu[1] != s0_gpu
        if int(diff_mask.sum().item()) > n // 2:
            diff_mask = ~diff_mask

    n_diff = int(diff_mask.sum().item())
    if n_diff == 0 or n_diff >= int(0.80 * n):
        return None, 0

    is_frust = phi_gpu < float(frust_phi_crit)
    # 1-hop frustrated boundary spins adjacent to diff_mask
    adj_to_diff = diff_mask[row] & (~diff_mask[col]) & is_frust[col]
    if not adj_to_diff.any():
        return None, 0

    dil1 = diff_mask.clone()
    dil1[col[adj_to_diff]] = True
    n_added = int(dil1.sum().item()) - n_diff

    cands = [torch.where(dil1, -s0_gpu, s0_gpu)]

    # 2-hop frustrated boundary dilation for thick frustrated shells
    adj2 = dil1[row] & (~dil1[col]) & is_frust[col]
    if adj2.any():
        dil2 = dil1.clone()
        dil2[col[adj2]] = True
        if int(dil2.sum().item()) < int(0.85 * n):
            cands.append(torch.where(dil2, -s0_gpu, s0_gpu))

    return torch.stack(cands, dim=0), n_added


@torch.no_grad()
def corr_tunnel_rg_solve_gpu(
    k: NativeCudaKernels,
    elite_in: np.ndarray | torch.Tensor,
    g: SparseIsingGraph,
    device: torch.device,
    seed: int,
    *,
    gate: AEGSelfGate | None = None,
    now_s: float = 0.0,
    use_hub_bridges: bool = False,
    use_frust_tunnel: bool = False,
    rigid_theta: float = 0.25,
    bridge_tau: float = 0.85,
    frust_phi_crit: float = 0.45,
    depth: int = 0,
    max_depth: int = 3,
    direct_solve_max_m: int = 384,
    mv_mode: str = "csr",
    return_gpu: bool = False,
    anti_percolation: bool = True,
    max_domain_frac: float = 0.25,
    use_macro_pt: bool = True,
    macro_pt_max_m: int = 512,
    macro_pt_sweeps: int = 180,
) -> tuple[np.ndarray | torch.Tensor, float, dict[str, Any]]:
    """Unified 100%-GPU CorrCore / CorrBridge / CorrTunnel RG solver (strictly FP64 monotonic)."""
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

    dom_gpu, m, used_tau, n_bridges = corr_backbone_domains_gpu(
        k, elite_gpu, g, target_max_domains=cap,
        rigid_theta=rigid_theta,
        anti_percolation=anti_percolation,
        max_domain_frac=max_domain_frac,
        use_hub_bridges=(use_hub_bridges and depth == 0),
        bridge_tau=bridge_tau,
    )
    if m > cap:
        dom_gpu, m = absorb_smallest_connected_domains_gpu(k, dom_gpu, m, g, cap)

    largest_dom_frac = float(torch.bincount(dom_gpu, minlength=max(1, m)).max().item()) / float(g.n)
    _, _, eu, ev, _, _ = _ensure_gpu_csr_and_edges(g, device)
    inter_edge_frac = float((dom_gpu[eu] != dom_gpu[ev]).to(torch.float32).mean().item()) if eu.numel() > 0 else 1.0

    has_field = bool(np.any(g.h_np != 0.0))
    abort_reason = gate.check_structural_abort(m, g.n, largest_dom_frac, inter_edge_frac, depth, has_field=has_field) if gate is not None else None
    if abort_reason is not None or m <= 1 or m >= g.n:
        dt = time.perf_counter() - t_call0
        if depth == 0 and gate is not None:
            gate.record_call(now_s, base_fp64, 0.0, dt, largest_dom_frac, inter_edge_frac, aborted_reason=abort_reason or "trivial")
        out_s = s0_gpu.clone() if return_gpu else s0_gpu.detach().cpu().numpy().copy()
        return out_s, base_fp64, {
            "depth": depth, "m": m, "used_tau": used_tau, "bridges": n_bridges,
            "mode": "fast_abort" if abort_reason else "trivial",
            "largest_dom_frac": round(largest_dom_frac, 5), "gain": 0.0,
        }

    # Exact FP64 contraction on ORIGINAL Hamiltonian (guarantees exact monotonicity!)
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
            sub_elites = select_diverse_elites(p_m_np, psc_m_np, k_elite=7, min_hamming_frac=0.02)
            if sub_elites.shape[0] >= 2:
                rec_tau_gpu, rec_fp64, rec_info = corr_tunnel_rg_solve_gpu(
                    k, sub_elites, macro_g, device, seed=seed + 37 * (depth + 1),
                    gate=None, use_hub_bridges=False, use_frust_tunnel=False,
                    rigid_theta=rigid_theta, depth=depth + 1, max_depth=max_depth,
                    direct_solve_max_m=direct_solve_max_m, mv_mode=mv_mode, return_gpu=True,
                    anti_percolation=anti_percolation, max_domain_frac=max_domain_frac,
                    use_macro_pt=use_macro_pt, macro_pt_max_m=macro_pt_max_m, macro_pt_sweeps=macro_pt_sweeps,
                )
                levels_trace.extend(rec_info.get("levels", []))
                if rec_fp64 > best_macro_fp64 + 1e-6:
                    best_tau_gpu = rec_tau_gpu
                    best_macro_fp64 = rec_fp64
                    mode = f"corr_depth_{depth + 1}"

    s_lifted_gpu = (s0_gpu * best_tau_gpu[dom_gpu]).contiguous()
    pol_t, _ = sparse_1flip_polish(s_lifted_gpu.unsqueeze(0), g, max_passes=12, mv_mode=mv_mode)
    final_gpu = pol_t[0]
    final_fp64 = exact_fp64_sparse_score_gpu(final_gpu, g)

    # Optional Component 3: Frustration-Gated Q-Tunnel Boundary Dilation (100% GPU, strictly monotonic!)
    tunnel_improved = False
    n_frust_bnd = 0
    if use_frust_tunnel and depth == 0:
        phi_gpu = compute_local_satisfaction_gpu(s0_gpu, g)
        dil_cands, n_frust_bnd = frustration_gated_dilate_gpu(
            s0_gpu, final_gpu, elite_gpu, g, phi_gpu, frust_phi_crit=frust_phi_crit
        )
        if dil_cands is not None:
            dil_pol, _ = sparse_1flip_polish(dil_cands, g, max_passes=16, mv_mode=mv_mode)
            for i in range(int(dil_pol.shape[0])):
                sc_d = exact_fp64_sparse_score_gpu(dil_pol[i], g)
                if sc_d > final_fp64 + 1e-6:
                    final_fp64 = sc_d
                    final_gpu = dil_pol[i].clone()
                    tunnel_improved = True

    gain = max(0.0, final_fp64 - base_fp64)
    dt = time.perf_counter() - t_call0
    if depth == 0 and gate is not None:
        gate.record_call(now_s, base_fp64, gain, dt, largest_dom_frac, inter_edge_frac, aborted_reason=None)

    if final_fp64 < base_fp64:
        out_s = s0_gpu.clone() if return_gpu else s0_gpu.detach().cpu().numpy().copy()
        return out_s, base_fp64, {"depth": depth, "m": m, "used_tau": used_tau, "mode": "guard_revert", "gain": 0.0}

    out_s = final_gpu.clone() if return_gpu else final_gpu.detach().cpu().numpy().copy()
    return out_s, final_fp64, {
        "depth": depth, "m": m, "used_tau": used_tau, "bridges": n_bridges,
        "frust_bnd": n_frust_bnd, "tunnel_improved": tunnel_improved,
        "mode": mode, "levels": levels_trace,
        "largest_dom_frac": round(largest_dom_frac, 5), "gain": round(gain, 4),
    }


@torch.no_grad()
def run_corr_tunnel_dsb_gpu(
    k: NativeCudaKernels,
    g: SparseIsingGraph,
    device: torch.device,
    budget_s: float,
    seed: int,
    *,
    gate_enabled: bool = False,
    use_hub_bridges: bool = False,
    use_frust_tunnel: bool = False,
    k_elite: int = 9,
    batch: int = 64,
    ramp_steps: int = 1200,
    return_best_spin: bool = False,
) -> dict[str, Any]:
    """End-to-end 100%-GPU Native CUDA dSB + CorrCore / CorrBridge / CorrTunnel RG."""
    g.to_device(device)
    indptr_i32, indices_i32, _, _, _, _ = _ensure_gpu_csr_and_edges(g, device)
    weights_f32 = g._weights_f32
    h_f32 = g._h_f32
    use_csr_h = (g.max_deg > 256) or bool(np.any(g.h_np != 0.0))

    n = g.n
    gen = torch.Generator(device=device).manual_seed(seed)
    c0 = 0.5 / max(1e-6, g.frobenius_norm / math.sqrt(max(1, n)))

    ni32 = g.nbr_idx_gpu.to(torch.int32).contiguous() if not use_csr_h else None
    nw32 = g.nbr_w_gpu.to(torch.float32).contiguous() if not use_csr_h else None

    x_nB = torch.empty((n, batch), device=device, dtype=torch.float32)
    y_nB = torch.empty((n, batch), device=device, dtype=torch.float32)
    s_in_nB = torch.empty((n, batch), device=device, dtype=torch.float32)
    s_out_nB = torch.empty((n, batch), device=device, dtype=torch.float32)
    energies_B = torch.empty(batch, device=device, dtype=torch.float32)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    gate = AEGSelfGate(enabled=gate_enabled)
    best_score = -1e30
    best_spin_gpu: torch.Tensor | None = None
    pool_spins_gpu: torch.Tensor | None = None
    pool_scores: list[float] = []
    max_pool = 32
    ramps = 0
    rg_calls = 0
    rg_gains = 0
    tunnel_hits = 0
    total_bridges = 0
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

        new_spins, new_scores = [], []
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
            elites_gpu = select_diverse_elites_gpu(pool_spins_gpu, sc_arr, k_elite=k_elite, min_hamming_frac=0.025)
            if int(elites_gpu.shape[0]) >= 2:
                rg_calls += 1
                before = best_score
                s_new_gpu, sc_new, info = corr_tunnel_rg_solve_gpu(
                    k, elites_gpu, g, device, seed=seed + rg_calls * 197,
                    gate=gate if gate_enabled else None, now_s=now_s,
                    use_hub_bridges=use_hub_bridges, use_frust_tunnel=use_frust_tunnel,
                    return_gpu=True,
                )
                total_bridges += int(info.get("bridges", 0))
                if info.get("tunnel_improved"):
                    tunnel_hits += 1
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
    out: dict[str, Any] = {
        "best_fp64": exact_fp64_sparse_score_gpu(best_spin_gpu, g) if best_spin_gpu is not None else -1e30,
        "wall_s": round(time.perf_counter() - t0, 3),
        "ramps": ramps,
        "rg_calls": rg_calls,
        "rg_gains": rg_gains,
        "tunnel_hits": tunnel_hits,
        "total_bridges": total_bridges,
        "rg_time_s": round(rg_time_s, 3),
        "gate_disabled": gate.disabled,
    }
    if return_best_spin and best_spin_gpu is not None:
        out["best_spin"] = best_spin_gpu.detach().cpu().numpy().copy()
    return out


def run_corr_tunnel_pt_icm_gpu(
    k: NativeCudaKernels,
    g: SparseIsingGraph,
    device: torch.device,
    budget_s: float,
    seed: int,
    *,
    gate_enabled: bool = False,
    use_hub_bridges: bool = False,
    use_frust_tunnel: bool = False,
    k_elite: int = 9,
    n_temps: int = 64,
    beta_scale_mode: str = "mean",
    final_polish_passes: int = 200,
    rg_interval_s: float = 1.2,
    return_best_spin: bool = False,
) -> dict[str, Any]:
    """End-to-end Native CUDA AdaptPT+ICM + CorrCore / CorrBridge / CorrTunnel RG."""
    gate = AEGSelfGate(enabled=gate_enabled)
    t0_ref = [time.perf_counter()]
    stats = {"tunnel_hits": 0, "total_bridges": 0}

    def _solver(elite_np, graph, dev, seed, **kwargs):
        now_s = time.perf_counter() - t0_ref[0]
        s_out, sc_out, info = corr_tunnel_rg_solve_gpu(
            k, elite_np, graph, dev, seed,
            gate=gate if gate_enabled else None,
            now_s=now_s,
            use_hub_bridges=use_hub_bridges,
            use_frust_tunnel=use_frust_tunnel,
        )
        stats["total_bridges"] += int(info.get("bridges", 0))
        if info.get("tunnel_improved"):
            stats["tunnel_hits"] += 1
        return s_out, sc_out, info

    res = run_native_cuda_pt_icm_unified(
        k, g, device, budget_s=budget_s, seed=seed,
        n_temps=n_temps, adaptive_beta=True, use_4lrg=True,
        rg_interval_s=rg_interval_s, rg_k_elite=k_elite, rg_solver=_solver,
        rg_should_skip=gate.should_skip_before_call if gate_enabled else None,
        beta_scale_mode=beta_scale_mode, final_polish_passes=final_polish_passes,
        return_best_spin=return_best_spin,
    )
    res["gate_disabled"] = gate.disabled
    res["tunnel_hits"] = stats["tunnel_hits"]
    res["total_bridges"] = stats["total_bridges"]
    return res
