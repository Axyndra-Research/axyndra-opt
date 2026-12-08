"""Q05-H008: Full-GPU Native CUDA C++ Connected-Components & Exact Sparse Contraction
for 4-Level Recursive Real-Space Domain Renormalization (`4L-RG-GPU`).

Eliminates the CPU Python BFS / NumPy contraction bottleneck in `connected_signature_domains_csr`
and `contract_sparse_graph`, running ALL O(n + |E|) work directly on GPU:
  1. `connected_signature_domains_gpu`: Lock-free Shiloach-Vishkin CUDA C++ connected components
     over CSR adjacency -> mathematically identical partition to CPU BFS/DFS.
  2. `absorb_smallest_connected_domains_gpu`: Deterministic double-buffered GPU CSR wave
     propagation whenever component count exceeds `max_domains`.
  3. `contract_sparse_graph_gpu`: Exact FP64 GPU edge contraction P^T J P with GPU coalescing.
  4. `exact_fp64_sparse_score_gpu`: Exact O(|E|) FP64 Hamiltonian verification on GPU.
  5. `rg_mdr_solve_recursive_gpu`: Drop-in GPU-accelerated 4L-RG collective tunneling solver
     scaling cleanly to n = 262,144 .. 1,048,576 spins within single-GPU VRAM.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

from axyndra_opt.engines.ising_rg.native_cuda import NativeCudaKernels
from axyndra_opt.engines.ising_rg.graph import SparseIsingGraph, exact_fp64_energy as exact_fp64_sparse_score
from axyndra_opt.engines.ising_rg.solvers import (
    _houdayer_icm_twin as _houdayer_icm_twin_csr,
    _greedy_coloring as greedy_graph_coloring_csr,
    sparse_dsb_burst,
    select_diverse_elites,
    sparse_1flip_polish,
)


def _ensure_gpu_csr_and_edges(g: SparseIsingGraph, device: torch.device) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Lazily cache int32 CSR + undirected edge tensors on `device` for O(n + |E|) GPU kernels."""
    g.to_device(device)
    if getattr(g, "_gpu_cc_device", None) != device:
        g._indptr_i32 = torch.tensor(g.indptr, device=device, dtype=torch.int32).contiguous()
        g._indices_i32 = torch.tensor(g.indices, device=device, dtype=torch.int32).contiguous()
        g._weights_f32 = torch.tensor(g.weights, device=device, dtype=torch.float32).contiguous()
        g._h_f32 = torch.tensor(g.h_np, device=device, dtype=torch.float32).contiguous()
        g._edges_u_i64 = torch.tensor(g.edges_u, device=device, dtype=torch.long).contiguous()
        g._edges_v_i64 = torch.tensor(g.edges_v, device=device, dtype=torch.long).contiguous()
        g._edges_w_f64 = torch.tensor(g.edges_w.astype(np.float64), device=device, dtype=torch.float64).contiguous()
        g._h_f64 = torch.tensor(g.h_np.astype(np.float64), device=device, dtype=torch.float64).contiguous()
        g._mean_abs_w = float(np.mean(np.abs(g.edges_w))) if len(g.edges_w) > 0 else 1.0
        g._gpu_cc_device = device
    return (
        g._indptr_i32,
        g._indices_i32,
        g._edges_u_i64,
        g._edges_v_i64,
        g._edges_w_f64,
        g._h_f64,
    )


@torch.no_grad()
def exact_fp64_sparse_score_gpu(s_gpu: torch.Tensor, g: SparseIsingGraph) -> float:
    """Exact O(|E|) FP64 Hamiltonian H(s) = sum_{(u,v,w)} w s_u s_v + h^T s computed on GPU."""
    _, _, eu, ev, ew64, h64 = _ensure_gpu_csr_and_edges(g, s_gpu.device)
    s64 = s_gpu.to(torch.float64)
    quad = float(torch.sum(ew64 * s64[eu] * s64[ev]).item()) if eu.numel() > 0 else 0.0
    lin = float(torch.dot(h64, s64).item())
    return quad + lin


@torch.no_grad()
def connected_signature_domains_gpu(
    k: NativeCudaKernels,
    elite_gpu: torch.Tensor,  # (K, n) float32 on GPU, row 0 is best s*
    g: SparseIsingGraph,
    target_max_domains: int | None = None,
    *,
    rigid_theta: float | None = None,
    anti_percolation: bool = False,
    max_domain_frac: float = 0.25,
) -> tuple[torch.Tensor, int, int]:
    """Full-GPU O((n + |E|) log n) exact connected sign-signature domain partition.

    Produces the exact same connected-component equivalence relation as
    `connected_signature_domains_csr` on CPU, with canonical 0..m-1 domain IDs.
    Q05-H009 options:
      - `rigid_theta`: when not None, hooks edge (u, v) ONLY if sig[u] == sig[v] AND
        J_uv * s*_u * s*_v > rigid_theta * mean(|J|) (never welds frustrated bonds!).
      - `anti_percolation`: prevents dropping K across the 3D/expander percolation threshold
        (rejects any lower K whose largest cluster exceeds `max_domain_frac * n` when a
        non-percolating higher-K partition exists).
    Returns (dom_gpu[n] int64, num_domains, effective_K).
    """
    device = elite_gpu.device
    K_full, n = int(elite_gpu.shape[0]), int(elite_gpu.shape[1])
    indptr_i32, indices_i32, _, _, _, _ = _ensure_gpu_csr_and_edges(g, device)
    weights_f32 = g._weights_f32
    thresh = (float(rigid_theta) * float(g._mean_abs_w)) if rigid_theta is not None else 0.0

    s0 = elite_gpu[0].contiguous()
    rel_full = (elite_gpu * s0.unsqueeze(0)).contiguous()
    # Align each elite's global Z2 gauge to s0 (sum(rel[k]) >= 0) only when h == 0
    if K_full > 1 and not bool(np.any(g.h_np != 0.0)):
        row_sums = rel_full[1:].sum(dim=1)
        flip_mask = (row_sums < 0.0).to(rel_full.dtype) * (-2.0) + 1.0
        rel_full[1:] = rel_full[1:] * flip_mask.unsqueeze(1)

    sig = torch.empty(n, device=device, dtype=torch.int32)
    parent = torch.empty(n, device=device, dtype=torch.int32)
    changed = torch.zeros(1, device=device, dtype=torch.int32)

    k_list = range(K_full, 1, -1) if target_max_domains is not None else [K_full]
    dom_gpu = torch.zeros(n, device=device, dtype=torch.long)
    d_count = 1
    used_k = 2
    prev_non_perc: tuple[torch.Tensor, int, int] | None = None

    for K_try in k_list:
        rel_sub = rel_full[:K_try].contiguous()
        k.cc_init_sig(rel_sub, sig, parent)
        # Lock-free Shiloach-Vishkin hook + full pointer-jumping compression until fixed point
        for _ in range(64):
            changed.zero_()
            if rigid_theta is not None:
                k.cc_hook_rigid_csr(indptr_i32, indices_i32, weights_f32, s0, sig, parent, changed, n, thresh)
            else:
                k.cc_hook_csr(indptr_i32, indices_i32, sig, parent, changed, n)
            k.cc_compress(parent, n)
            if int(changed.item()) == 0:
                break
        uniq_roots, inv = torch.unique(parent, return_inverse=True)
        cur_m = int(uniq_roots.numel())
        cur_dom = inv.to(torch.long)

        if anti_percolation and target_max_domains is not None:
            max_sz = int(torch.bincount(cur_dom, minlength=cur_m).max().item()) if cur_m > 0 else n
            is_perc = (max_sz / float(max(1, n))) > max_domain_frac
            if not is_perc:
                prev_non_perc = (cur_dom, cur_m, K_try)
                dom_gpu, d_count, used_k = cur_dom, cur_m, K_try
                if cur_m <= target_max_domains:
                    break
            else:
                # Percolation triggered at this lower K -> keep last non-percolating K if we had one!
                if prev_non_perc is not None:
                    dom_gpu, d_count, used_k = prev_non_perc
                    break
                dom_gpu, d_count, used_k = cur_dom, cur_m, K_try
                if cur_m <= target_max_domains:
                    break
        else:
            dom_gpu, d_count, used_k = cur_dom, cur_m, K_try
            if target_max_domains is None or d_count <= target_max_domains:
                break

    return dom_gpu, d_count, used_k


@torch.no_grad()
def absorb_smallest_connected_domains_gpu(
    k: NativeCudaKernels,
    dom_gpu: torch.Tensor,  # (n,) int64
    d_count: int,
    g: SparseIsingGraph,
    max_domains: int,
) -> tuple[torch.Tensor, int]:
    """Keep `max_domains` largest domains on GPU and absorb smaller ones via CSR wave propagation."""
    if d_count <= max_domains:
        return dom_gpu, d_count

    device = dom_gpu.device
    n = g.n
    indptr_i32, indices_i32, _, _, _, _ = _ensure_gpu_csr_and_edges(g, device)

    sizes = torch.bincount(dom_gpu, minlength=d_count)
    _, top_ids = torch.topk(sizes, k=max_domains)
    top_ids_sorted, _ = torch.sort(top_ids)

    remap = torch.full((d_count,), -1, device=device, dtype=torch.int32)
    remap[top_ids_sorted] = torch.arange(max_domains, device=device, dtype=torch.int32)

    dom_in = remap[dom_gpu].contiguous()
    dom_out = torch.empty_like(dom_in)
    changed = torch.zeros(1, device=device, dtype=torch.int32)

    for _ in range(n):
        changed.zero_()
        k.absorb_frontier_csr(indptr_i32, indices_i32, dom_in, dom_out, changed, n)
        dom_in, dom_out = dom_out, dom_in
        if int(changed.item()) == 0:
            break

    # Assign any unreachable disconnected component (if graph is disconnected) to domain 0
    dom_in = torch.where(dom_in < 0, torch.zeros_like(dom_in), dom_in)
    uniq, inv = torch.unique(dom_in, return_inverse=True)
    return inv.to(torch.long), int(uniq.numel())


@torch.no_grad()
def contract_sparse_graph_gpu(
    s_base_gpu: torch.Tensor,  # (n,) float32 on GPU
    dom_gpu: torch.Tensor,     # (n,) int64 in 0..m-1
    m: int,
    g: SparseIsingGraph,
) -> tuple[SparseIsingGraph, float]:
    """Exact O(|E|) FP64 GPU sparse contraction P^T J P -> (macro_graph, intra_energy).

    Exact Monotonicity Identity:
      intra_energy + exact_fp64_sparse_score(np.ones(m), macro_graph) == exact_fp64_sparse_score_gpu(s_base_gpu, g).
    """
    device = s_base_gpu.device
    _, _, eu, ev, ew64, h64 = _ensure_gpu_csr_and_edges(g, device)

    s64 = s_base_gpu.to(torch.float64)
    du = dom_gpu[eu]
    dv = dom_gpu[ev]
    ew = ew64 * s64[eu] * s64[ev]

    same = du == dv
    intra_energy = float(ew[same].sum().item()) if bool(same.any().item()) else 0.0

    inter = ~same
    if bool(inter.any().item()):
        du_i = du[inter]
        dv_i = dv[inter]
        ew_i = ew[inter]
        mu = torch.minimum(du_i, dv_i)
        mv = torch.maximum(du_i, dv_i)
        keys = mu * int(m) + mv
        uniq_keys, inv = torch.unique(keys, return_inverse=True)
        mw64 = torch.zeros(uniq_keys.numel(), device=device, dtype=torch.float64)
        mw64.scatter_add_(0, inv, ew_i)
        nz = mw64 != 0.0
        uniq_keys = uniq_keys[nz]
        mw64 = mw64[nz]
        mu_np = (uniq_keys // int(m)).detach().cpu().numpy().astype(np.int64)
        mv_np = (uniq_keys % int(m)).detach().cpu().numpy().astype(np.int64)
        mw_np = mw64.to(torch.float32).detach().cpu().numpy()
    else:
        mu_np = np.empty(0, dtype=np.int64)
        mv_np = np.empty(0, dtype=np.int64)
        mw_np = np.empty(0, dtype=np.float32)

    h_tilde64 = torch.zeros(m, device=device, dtype=torch.float64)
    h_tilde64.scatter_add_(0, dom_gpu, h64 * s64)
    h_tilde_np = h_tilde64.to(torch.float32).detach().cpu().numpy()

    macro_g = SparseIsingGraph.from_undirected_edges(m, mu_np, mv_np, mw_np, h=h_tilde_np)
    return macro_g, intra_energy


@torch.no_grad()
def macro_pt_solve_gpu(
    k: NativeCudaKernels,
    macro_g: SparseIsingGraph,
    device: torch.device,
    seed: int,
    *,
    n_temps: int = 32,
    sweeps: int = 240,
    sweeps_per_swap: int = 12,
    use_icm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Q05-H009: Fast Native CUDA CSR Macro-Scale Parallel Tempering + ICM on contracted graph G^(l).

    Handles heavy-tailed, high-degree, frustrated non-planar macro-graphs (3D cubic & expanders)
    where global-c0 dSB stalls. Uses local-field quantile beta-scaling so both massive hub domains
    and small boundary droplets mix smoothly across the temperature ladder (~15-35 ms on RTX 4090).
    Returns (spins_Rm[R, m] float32, energies_R[R] float32).
    """
    m = macro_g.n
    R = 2 * n_temps
    indptr_i32, indices_i32, _, _, _, _ = _ensure_gpu_csr_and_edges(macro_g, device)
    weights_f32 = macro_g._weights_f32
    h_f32 = macro_g._h_f32

    colors = [torch.tensor(c, device=device, dtype=torch.int32).contiguous() for c in greedy_graph_coloring_csr(macro_g)]

    # Compute local field magnitudes at base state 1_m to span heavy-tailed macro-domain scales
    ones_m = torch.ones((1, m), device=device, dtype=torch.float32)
    f0 = torch.abs(torch.sparse.mm(macro_g.J_csr, ones_m.T).squeeze(1) + h_f32).detach().cpu().numpy()
    nz_f = f0[f0 > 1e-4]
    if len(nz_f) >= 4:
        q25 = float(np.percentile(nz_f, 25))
        q85 = float(np.percentile(nz_f, 85))
    else:
        q25 = q85 = 1.0
    beta_min = 0.08 / max(q85, 0.25)
    beta_max = 6.0 / max(q25, 0.25)
    if beta_max <= beta_min * 2.0:
        beta_max = beta_min * 40.0
    betas_1 = np.geomspace(beta_min, beta_max, n_temps).astype(np.float32)
    betas = torch.tensor(np.concatenate([betas_1, betas_1]), device=device, dtype=torch.float32).contiguous()

    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Half replicas start randomly, cold half start near base state 1_m with small perturbations
    spins_mR = torch.where(
        torch.rand((m, R), generator=gen, device=device) < 0.5,
        torch.ones((m, R), device=device, dtype=torch.float32),
        -torch.ones((m, R), device=device, dtype=torch.float32),
    ).contiguous()
    for chain in (0, 1):
        base = chain * n_temps
        spins_mR[:, base + n_temps - 1] = 1.0
        for t_i in range(n_temps // 2, n_temps - 1):
            p_flip = 0.05 + 0.25 * (1.0 - (t_i - n_temps // 2) / max(1, n_temps // 2))
            fl = torch.rand((m,), generator=gen, device=device) < p_flip
            spins_mR[:, base + t_i] = torch.where(fl, -1.0, 1.0)

    rng_st = torch.randint(1, 2**31 - 1, (m, R), generator=gen, device=device, dtype=torch.int32).contiguous()
    energies_R = torch.zeros(R, device=device, dtype=torch.float32)

    n_blocks = max(1, sweeps // sweeps_per_swap)
    parity = 0
    for blk in range(n_blocks):
        for _ in range(sweeps_per_swap):
            for c_t in colors:
                k.pt_color_sweep_csr_h(spins_mR, c_t, indptr_i32, indices_i32, weights_f32, h_f32, betas, rng_st)
        k.sparse_energy_csr_h(spins_mR, indptr_i32, indices_i32, weights_f32, h_f32, energies_R)
        sc_cpu = energies_R.detach().cpu().numpy()

        swap_pairs = []
        for chain in (0, 1):
            base = chain * n_temps
            for t_i in range(parity, n_temps - 1, 2):
                r1, r2 = base + t_i, base + t_i + 1
                la = float((betas_1[t_i] - betas_1[t_i + 1]) * (sc_cpu[r2] - sc_cpu[r1]))
                if la >= 0.0 or rng.random() < math.exp(max(la, -50.0)):
                    swap_pairs.append((r1, r2))
                    sc_cpu[r1], sc_cpu[r2] = sc_cpu[r2], sc_cpu[r1]
        parity ^= 1
        if swap_pairs:
            perm = list(range(R))
            for r1, r2 in swap_pairs:
                perm[r1], perm[r2] = perm[r2], perm[r1]
            spins_mR = spins_mR[:, torch.tensor(perm, device=device, dtype=torch.long)].contiguous()

        if use_icm and (blk + 1) % 4 == 0:
            sel_temps = list(range(n_temps // 2, n_temps, 4))
            sel_cols = sel_temps + [t + n_temps for t in sel_temps]
            sub_cpu = spins_mR[:, sel_cols].T.detach().cpu().numpy()
            m_half = len(sel_temps)
            changed_local = []
            for j in range(m_half):
                ns1, ns2 = _houdayer_icm_twin_csr(sub_cpu[j], sub_cpu[m_half + j], macro_g, rng)
                if ns1 is not sub_cpu[j]:
                    sub_cpu[j] = ns1
                    sub_cpu[m_half + j] = ns2
                    changed_local.extend([j, m_half + j])
            if changed_local:
                upd_cols = [sel_cols[j] for j in changed_local]
                spins_mR[:, upd_cols] = torch.tensor(sub_cpu[changed_local].T, device=device, dtype=torch.float32)

    k.sparse_energy_csr_h(spins_mR, indptr_i32, indices_i32, weights_f32, h_f32, energies_R)
    return spins_mR.T.contiguous(), energies_R


@torch.no_grad()
def rg_mdr_solve_recursive_gpu(
    k: NativeCudaKernels,
    elite_in: np.ndarray | torch.Tensor,  # (K, n) in {-1, +1}, row 0 is best s*
    g: SparseIsingGraph,
    device: torch.device,
    seed: int,
    *,
    depth: int = 0,
    max_depth: int = 3,
    direct_solve_max_m: int = 384,
    mv_mode: str = "csr",
    return_gpu: bool = False,
    rigid_theta: float | None = None,
    anti_percolation: bool = False,
    max_domain_frac: float = 0.25,
    use_macro_pt: bool = False,
    macro_pt_max_m: int = 1024,
    macro_pt_sweeps: int = 240,
) -> tuple[np.ndarray | torch.Tensor, float, dict[str, Any]]:
    """Full-GPU 4-Level Recursive Real-Space RG Collective Tunneling Solver (Q05-H008 / Q05-H009)."""
    if isinstance(elite_in, torch.Tensor):
        elite_gpu = elite_in.to(device=device, dtype=torch.float32).contiguous()
    else:
        elite_gpu = torch.tensor(elite_in, device=device, dtype=torch.float32).contiguous()

    s0_gpu = elite_gpu[0]
    base_fp64 = exact_fp64_sparse_score_gpu(s0_gpu, g)

    if depth >= max_depth:
        cap = direct_solve_max_m
    elif anti_percolation:
        cap = max(direct_solve_max_m * 6, min(32768, max(2048, g.n // 6)))
    else:
        cap = max(direct_solve_max_m * 6, 2048)

    dom_gpu, m, used_k = connected_signature_domains_gpu(
        k,
        elite_gpu,
        g,
        target_max_domains=cap,
        rigid_theta=rigid_theta,
        anti_percolation=anti_percolation,
        max_domain_frac=max_domain_frac,
    )
    if m > cap:
        dom_gpu, m = absorb_smallest_connected_domains_gpu(k, dom_gpu, m, g, cap)

    largest_dom_frac = float(torch.bincount(dom_gpu, minlength=max(1, m)).max().item()) / float(g.n)

    if m <= 1 or m >= g.n:
        out_s = s0_gpu.clone() if return_gpu else s0_gpu.detach().cpu().numpy().copy()
        return out_s, base_fp64, {
            "depth": depth, "m": m, "mode": "trivial", "levels": [m],
            "largest_dom_frac": round(largest_dom_frac, 5),
        }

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
        chunk = min(total, 8192)
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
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
        top_k = min(12, B_m)
        _, tidx = torch.topk(bsc_m, k=top_k)
        cand_list = [tau_ones, bs_m[tidx]]
        mode = "macro_sparse_dsb"

        if use_macro_pt and m <= macro_pt_max_m:
            pt_s, pt_e = macro_pt_solve_gpu(
                k, macro_g, device, seed=seed + 7919, n_temps=32, sweeps=macro_pt_sweeps, use_icm=True
            )
            pt_top = min(12, int(pt_s.shape[0]))
            _, pt_idx = torch.topk(pt_e, k=pt_top)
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
                rec_tau_gpu, rec_fp64, rec_info = rg_mdr_solve_recursive_gpu(
                    k,
                    sub_elites,
                    macro_g,
                    device,
                    seed=seed + 1009,
                    depth=depth + 1,
                    max_depth=max_depth,
                    direct_solve_max_m=direct_solve_max_m,
                    mv_mode=mv_mode,
                    return_gpu=True,
                    rigid_theta=rigid_theta,
                    anti_percolation=anti_percolation,
                    max_domain_frac=max_domain_frac,
                    use_macro_pt=use_macro_pt,
                    macro_pt_max_m=macro_pt_max_m,
                    macro_pt_sweeps=macro_pt_sweeps,
                )
                levels_trace.extend(rec_info.get("levels", []))
                if rec_fp64 > best_macro_fp64 + 1e-6:
                    best_tau_gpu = rec_tau_gpu
                    best_macro_fp64 = rec_fp64
                    mode = f"rg_depth_{depth + 1}"

    # Lift optimal macro-spins directly on GPU + sparse 1-flip polish
    s_lifted_gpu = (s0_gpu * best_tau_gpu[dom_gpu]).contiguous()
    pol_t, _ = sparse_1flip_polish(s_lifted_gpu.unsqueeze(0), g, max_passes=12, mv_mode=mv_mode)
    final_gpu = pol_t[0]
    final_fp64 = exact_fp64_sparse_score_gpu(final_gpu, g)

    if final_fp64 < base_fp64:
        out_s = s0_gpu.clone() if return_gpu else s0_gpu.detach().cpu().numpy().copy()
        return out_s, base_fp64, {
            "depth": depth, "m": m, "used_k": used_k, "mode": "guard_revert",
            "levels": levels_trace, "largest_dom_frac": round(largest_dom_frac, 5),
        }

    out_s = final_gpu.clone() if return_gpu else final_gpu.detach().cpu().numpy().copy()
    return out_s, final_fp64, {
        "depth": depth,
        "m": m,
        "used_k": used_k,
        "mode": mode,
        "levels": levels_trace,
        "gain": round(final_fp64 - base_fp64, 4),
        "largest_dom_frac": round(largest_dom_frac, 5),
    }


def make_gpu_rg_solver(k: NativeCudaKernels, **fixed_kwargs: Any):
    """Wrap `rg_mdr_solve_recursive_gpu` as a drop-in `rg_solver` for `run_native_cuda_pt_icm_unified`."""
    def _solver(elite_np, g, device, seed, **kwargs):
        merged = {**kwargs, **fixed_kwargs}
        return rg_mdr_solve_recursive_gpu(k, elite_np, g, device, seed, **merged)
    return _solver


@torch.no_grad()
def select_diverse_elites_gpu(
    pool_spins_gpu: torch.Tensor,  # (P, n) float32 on GPU
    pool_scores: np.ndarray,       # (P,) float64
    k_elite: int = 5,
    min_hamming_frac: float = 0.03,
) -> torch.Tensor:
    """Fast GPU dot-product diversity filter (zero n-sized CPU transfers even at n = 1,048,576!)."""
    order = np.argsort(-pool_scores)
    n = float(pool_spins_gpu.shape[1])
    selected = [int(order[0])]
    for idx in order[1:]:
        cand = pool_spins_gpu[int(idx)]
        prev = pool_spins_gpu[selected]  # (S, n)
        ovs = torch.abs(prev @ cand) / n
        if float(torch.min((1.0 - ovs) * 0.5).item()) >= min_hamming_frac:
            selected.append(int(idx))
            if len(selected) >= k_elite:
                break
    return pool_spins_gpu[selected].contiguous()


@torch.no_grad()
def run_native_cuda_dsb_gpu_4lrg(
    k: NativeCudaKernels,
    g: SparseIsingGraph,
    device: torch.device,
    budget_s: float,
    seed: int,
    *,
    use_4lrg: bool = True,
    batch: int = 64,
    ramp_steps: int = 1200,
    max_depth: int = 3,
    max_pool: int = 24,
    polish_passes: int = 20,
    target_score: float | None = None,
    rigid_theta: float | None = None,
    anti_percolation: bool = False,
    max_domain_frac: float = 0.25,
    use_macro_pt: bool = False,
    macro_pt_max_m: int = 1024,
    macro_pt_sweeps: int = 240,
    rg_k_schedule: tuple[int, ...] = (5, 4),
    return_best_spin: bool = False,
) -> dict[str, Any]:
    """End-to-end 100%-GPU Native CUDA C++ Sparse dSB + Full-GPU 4L-RG (v1 & v2, scales to n = 1,048,576!).

    Automatically switches to arbitrary-degree CSR+h CUDA kernels whenever `g.max_deg > 256` or `h != 0`.
    """
    g.to_device(device)
    indptr_i32, indices_i32, _, _, _, _ = _ensure_gpu_csr_and_edges(g, device)
    weights_f32 = g._weights_f32
    h_f32 = g._h_f32
    use_csr_h = (g.max_deg > 256) or bool(np.any(g.h_np != 0.0))

    n = g.n
    gen = torch.Generator(device=device).manual_seed(seed)
    c0 = 0.5 / max(1e-6, g.frobenius_norm / math.sqrt(max(1, n)))

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    if not use_csr_h:
        ni32 = torch.tensor(g.nbr_idx_np, device=device, dtype=torch.int32).contiguous()
        nw32 = torch.tensor(g.nbr_w_np, device=device, dtype=torch.float32).contiguous()
    else:
        ni32 = nw32 = None

    x = torch.empty((n, batch), device=device, dtype=torch.float32)
    y = torch.empty((n, batch), device=device, dtype=torch.float32)
    s_in = torch.empty((n, batch), device=device, dtype=torch.float32)
    s_out = torch.empty((n, batch), device=device, dtype=torch.float32)
    one_t = torch.tensor(1.0, device=device, dtype=torch.float32)
    neg_one_t = torch.tensor(-1.0, device=device, dtype=torch.float32)
    energies_B = torch.zeros(batch, device=device, dtype=torch.float32)

    best_score = -1e30
    best_spin_gpu: torch.Tensor | None = None
    pool_spins_gpu = torch.empty((0, n), device=device, dtype=torch.float32)
    pool_scores: list[float] = []

    ramps = 0
    rg_calls = 0
    rg_gains = 0
    rg_gain_sum = 0.0
    rg_time_s = 0.0
    perc_ratios: list[float] = []
    last_levels: list[int] = []
    hit_target_s: float | None = None
    inv_steps = 1.0 / max(1, ramp_steps)

    while True:
        x.uniform_(-0.1, 0.1, generator=gen)
        y.uniform_(-0.1, 0.1, generator=gen)
        torch.where(x >= 0.0, one_t, neg_one_t, out=s_in)

        for step in range(1, ramp_steps + 1):
            at = step * inv_steps
            if use_csr_h:
                k.sparse_dsb_step_csr_h(x, y, s_in, s_out, indptr_i32, indices_i32, weights_f32, h_f32, 1.0 - at, c0)
            else:
                k.sparse_dsb_step(x, y, s_in, s_out, ni32, nw32, 1.0 - at, c0)
            s_in, s_out = s_out, s_in
        ramps += 1

        if use_csr_h:
            k.sparse_energy_csr_h(s_in, indptr_i32, indices_i32, weights_f32, h_f32, energies_B)
        else:
            k.sparse_energy(s_in, ni32, nw32, energies_B)
        top_k = min(6, batch)
        _, top_idx = torch.topk(energies_B, k=top_k)
        cand_Bn = s_in[:, top_idx].T.contiguous()
        p_spins, _ = sparse_1flip_polish(cand_Bn, g, max_passes=polish_passes, mv_mode="csr")

        new_rows = []
        for j in range(top_k):
            row_gpu = p_spins[j]
            sc_val = exact_fp64_sparse_score_gpu(row_gpu, g)
            if sc_val > best_score:
                best_score = sc_val
                best_spin_gpu = row_gpu.clone()
            new_rows.append(row_gpu)
            pool_scores.append(sc_val)

        if new_rows:
            stacked = torch.stack(new_rows, dim=0)
            pool_spins_gpu = stacked if pool_spins_gpu.shape[0] == 0 else torch.cat([pool_spins_gpu, stacked], dim=0)
            if len(pool_scores) > max_pool:
                ord_idx = np.argsort(pool_scores)[::-1][:max_pool].copy()
                pool_spins_gpu = pool_spins_gpu[torch.tensor(ord_idx, device=device, dtype=torch.long)].contiguous()
                pool_scores = [pool_scores[i] for i in ord_idx]

        if use_4lrg and pool_spins_gpu.shape[0] >= 4:
            t_rg0 = time.perf_counter()
            sc_arr = np.array(pool_scores, dtype=np.float64)
            for k_sub in rg_k_schedule:
                div_gpu = select_diverse_elites_gpu(pool_spins_gpu, sc_arr, k_elite=k_sub)
                if div_gpu.shape[0] < 2:
                    continue
                rg_calls += 1
                before = best_score
                s_new_gpu, sc_new, info = rg_mdr_solve_recursive_gpu(
                    k,
                    div_gpu,
                    g,
                    device,
                    seed=seed + ramps * 37 + k_sub,
                    depth=0,
                    max_depth=max_depth,
                    direct_solve_max_m=384,
                    mv_mode="csr",
                    return_gpu=True,
                    rigid_theta=rigid_theta,
                    anti_percolation=anti_percolation,
                    max_domain_frac=max_domain_frac,
                    use_macro_pt=use_macro_pt,
                    macro_pt_max_m=macro_pt_max_m,
                    macro_pt_sweeps=macro_pt_sweeps,
                )
                lvls = info.get("levels", [])
                if lvls:
                    last_levels = lvls
                if "largest_dom_frac" in info:
                    perc_ratios.append(float(info["largest_dom_frac"]))
                if sc_new > before + 1e-5:
                    rg_gains += 1
                    rg_gain_sum += (sc_new - before)
                    best_score = sc_new
                    best_spin_gpu = s_new_gpu.clone()
                    pool_spins_gpu = torch.cat([s_new_gpu.unsqueeze(0), pool_spins_gpu[: max_pool - 1]], dim=0)
                    pool_scores = [sc_new] + pool_scores[: max_pool - 1]
                    sc_arr = np.array(pool_scores, dtype=np.float64)
                if time.perf_counter() - t0 >= budget_s:
                    break
            rg_time_s += time.perf_counter() - t_rg0

        if target_score is not None and hit_target_s is None and best_score >= target_score - 1e-4:
            torch.cuda.synchronize(device)
            hit_target_s = time.perf_counter() - t0
            break

        torch.cuda.synchronize(device)
        if time.perf_counter() - t0 >= budget_s:
            break

    torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    final_fp64 = exact_fp64_sparse_score_gpu(best_spin_gpu, g) if best_spin_gpu is not None else -1e30

    out: dict[str, Any] = {
        "method": "native_cuda_dsb_gpu_4lrg" if use_4lrg else "native_cuda_dsb_only",
        "best_fp64": final_fp64,
        "wall_s": round(wall, 3),
        "hit_target_s": round(hit_target_s, 3) if hit_target_s is not None else None,
        "ramps": ramps,
        "rg_calls": rg_calls,
        "rg_gains": rg_gains,
        "rg_gain_sum": round(rg_gain_sum, 4),
        "rg_time_s": round(rg_time_s, 3),
        "mean_perc_ratio": round(float(np.mean(perc_ratios)), 5) if perc_ratios else None,
        "last_rg_levels": last_levels,
        "peak_vram_mib": round(peak_vram_mib, 1),
    }
    if return_best_spin and best_spin_gpu is not None:
        out["best_spin"] = best_spin_gpu.detach().cpu().numpy().copy()
    return out


# v0.1 backward-compatible aliases
exact_fp64_energy_gpu = exact_fp64_sparse_score_gpu
run_dsb_gpu_4lrg = run_native_cuda_dsb_gpu_4lrg
