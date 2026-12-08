"""Core GPU solvers for Axyndra RG-Ising:
  - 4-Level Recursive Real-Space Domain Renormalization (`rg_mdr_solve_recursive`)
  - Pure 128-Replica Graph-Colored PT + Houdayer ICM (`run_pt_icm`)
  - Sparse dSB + 1L-MDR / 4L-RG / ICM (`run_dsb_arm`)
  - Universal Accelerated 128-Replica PT + ICM + 4L-RG (`run_pt_icm_4lrg`)

Uses Native CUDA C++ PTX kernels automatically when available (via `rg_ising.native_cuda`),
falling back cleanly to pure PyTorch sparse GPU kernels otherwise.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

from axyndra_opt.engines.ising_rg.graph import SparseIsingGraph, exact_fp64_energy
from axyndra_opt.engines.ising_rg.native_cuda import NativeCudaKernels


# ---------------------------------------------------------------------------
# Sparse GPU Primitives & O(n + |E|) Connected Sign-Signature Contraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def _sparse_mv(spins: torch.Tensor, g: SparseIsingGraph) -> torch.Tensor:
    return torch.sparse.mm(g.J_csr, spins.T.contiguous()).T


@torch.no_grad()
def _sparse_score(spins: torch.Tensor, g: SparseIsingGraph) -> torch.Tensor:
    fld = _sparse_mv(spins, g)
    return 0.5 * (spins * fld).sum(dim=1) + (spins @ g.h_gpu)


@torch.no_grad()
def sparse_1flip_polish(
    spins: torch.Tensor, g: SparseIsingGraph, max_passes: int = 30, mv_mode: str = "csr"
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(K * Delta) per-pass GPU greedy 1-flip local polish (no dense n x n matrix)."""
    s = spins.clone()
    quad_fields = _sparse_mv(s, g)
    fields = quad_fields + g.h_gpu
    scores = 0.5 * (s * quad_fields).sum(dim=1) + (s @ g.h_gpu)
    K = s.shape[0]
    ar = torch.arange(K, device=s.device)

    if g.nbr_idx_gpu is not None:
        for _ in range(max_passes):
            deltas = -2.0 * s * fields
            best_d, best_i = deltas.max(dim=1)
            active = best_d > 1e-5
            if not active.any():
                break
            old_si = s[ar, best_i]
            flip_mask = active.to(s.dtype)
            s[ar, best_i] = torch.where(active, -old_si, old_si)
            scores = scores + best_d * flip_mask
            nb_i = g.nbr_idx_gpu[best_i]
            nb_w = g.nbr_w_gpu[best_i]
            fields.scatter_add_(1, nb_i, (-2.0 * old_si * flip_mask).unsqueeze(1) * nb_w)
    else:
        for _ in range(max_passes):
            deltas = -2.0 * s * fields
            best_d, best_i = deltas.max(dim=1)
            active = best_d > 1e-5
            if not active.any():
                break
            old_si = s[ar, best_i]
            s[ar, best_i] = torch.where(active, -old_si, old_si)
            quad_fields = _sparse_mv(s, g)
            fields = quad_fields + g.h_gpu
            scores = 0.5 * (s * quad_fields).sum(dim=1) + (s @ g.h_gpu)
    return s, scores


@torch.no_grad()
def _pytorch_dsb_burst(g: SparseIsingGraph, x: torch.Tensor, y: torch.Tensor, steps: int, c0: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_steps = 1.0 / max(1, steps)
    best_s = torch.where(x >= 0.0, 1.0, -1.0)
    best_sc = _sparse_score(best_s, g)
    for k in range(1, steps + 1):
        at = k * inv_steps
        s = torch.where(x >= 0.0, 1.0, -1.0)
        coupling = _sparse_mv(s, g) + g.h_gpu
        y.add_(-(1.0 - at) * x + c0 * coupling)
        x.add_(y)
        over = x.abs() > 1.0
        x = torch.where(over, torch.sign(x), x)
        y = torch.where(over, torch.zeros_like(y), y)
        if k % 32 == 0 or k == steps:
            sc = 0.5 * (s * (coupling - g.h_gpu)).sum(dim=1) + (s @ g.h_gpu)
            imp = sc > best_sc
            best_sc = torch.where(imp, sc, best_sc)
            best_s = torch.where(imp.unsqueeze(1), s, best_s)
    return best_s, best_sc


@torch.no_grad()
def sparse_dsb_burst(
    g: SparseIsingGraph, x: torch.Tensor, y: torch.Tensor, steps: int = 160, mv_mode: str = "csr"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    c0 = 0.5 / max(1e-6, g.frobenius_norm / math.sqrt(max(1, g.n)))
    best_s, best_sc = _pytorch_dsb_burst(g, x, y, steps=steps, c0=c0)
    return x, y, best_s, best_sc


def select_diverse_elites(spins_np: np.ndarray, scores_np: np.ndarray, k_elite: int = 5, min_hamming_frac: float = 0.03) -> np.ndarray:
    order = np.argsort(-scores_np)
    n = spins_np.shape[1]
    selected = [spins_np[order[0]]]
    for idx in order[1:]:
        cand = spins_np[idx]
        if all((1.0 - abs(float(np.dot(cand, prev))) / n) * 0.5 >= min_hamming_frac for prev in selected):
            selected.append(cand)
            if len(selected) >= k_elite:
                break
    return np.stack(selected, axis=0)


def connected_signature_domains(elite_np: np.ndarray, g: SparseIsingGraph, target_max_domains: int) -> tuple[np.ndarray, int, int]:
    """O(n + |E|) connected sign-signature domain partition (never collapses disconnected regions)."""
    K_full, n = elite_np.shape
    s0 = elite_np[0]
    rel_full = (elite_np * s0[None, :]).copy()
    for k in range(1, K_full):
        if np.sum(rel_full[k]) < 0:
            rel_full[k] = -rel_full[k]

    indptr, indices = g.indptr, g.indices
    dom = np.zeros(n, dtype=np.int64)
    d_count, used_k = 1, 2
    for K_try in range(K_full, 1, -1):
        sig = np.zeros(n, dtype=np.int64)
        for k in range(1, K_try):
            sig |= ((rel_full[k] < 0).astype(np.int64) << (k - 1))
        cur_dom = np.full(n, -1, dtype=np.int64)
        c_cnt = 0
        for start in range(n):
            if cur_dom[start] != -1:
                continue
            tsig = sig[start]
            cur_dom[start] = c_cnt
            stack = [start]
            while stack:
                u = stack.pop()
                for p in range(indptr[u], indptr[u + 1]):
                    v = indices[p]
                    if cur_dom[v] == -1 and sig[v] == tsig:
                        cur_dom[v] = c_cnt
                        stack.append(int(v))
            c_cnt += 1
        dom, d_count, used_k = cur_dom, c_cnt, K_try
        if d_count <= target_max_domains:
            break

    if d_count > target_max_domains:
        sizes = np.bincount(dom, minlength=d_count)
        keep = set(np.argsort(sizes)[::-1][:target_max_domains].tolist())
        remap = {old_d: new_i for new_i, old_d in enumerate(sorted(keep))}
        new_dom = np.full(n, -1, dtype=np.int64)
        queue: list[int] = []
        for i in range(n):
            d = int(dom[i])
            if d in remap:
                new_dom[i] = remap[d]
                queue.append(i)
        head = 0
        while head < len(queue):
            u = queue[head]; head += 1
            du = new_dom[u]
            for p in range(indptr[u], indptr[u + 1]):
                v = indices[p]
                if new_dom[v] == -1:
                    new_dom[v] = du
                    queue.append(int(v))
        new_dom[new_dom == -1] = 0
        uniq, inv = np.unique(new_dom, return_inverse=True)
        return inv.astype(np.int64), len(uniq), used_k
    return dom, d_count, used_k


def contract_sparse_graph(s_base: np.ndarray, dom: np.ndarray, m: int, g: SparseIsingGraph) -> tuple[SparseIsingGraph, float]:
    """Exact O(|E|) sparse contraction P^T J P preserving H_renorm(1_m) == H(s_base)."""
    du, dv = dom[g.edges_u], dom[g.edges_v]
    ew = g.edges_w.astype(np.float64) * s_base[g.edges_u].astype(np.float64) * s_base[g.edges_v].astype(np.float64)
    same = du == dv
    intra = float(np.sum(ew[same])) if np.any(same) else 0.0
    inter = ~same
    if np.any(inter):
        mu, mv, mw = du[inter], dv[inter], ew[inter].astype(np.float32)
    else:
        mu, mv, mw = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    h_tilde = np.bincount(dom, weights=g.h_np.astype(np.float64) * s_base.astype(np.float64), minlength=m).astype(np.float32)
    return SparseIsingGraph.from_undirected_edges(m, mu, mv, mw, h=h_tilde), intra


@torch.no_grad()
def rg_mdr_solve_recursive(
    elite_np: np.ndarray,
    g: SparseIsingGraph,
    device: torch.device,
    seed: int,
    *,
    depth: int = 0,
    max_depth: int = 3,
    direct_solve_max_m: int = 384,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """4-Level Recursive Real-Space Renormalization Group collective tunneling solver."""
    s0 = elite_np[0]
    base_fp64 = exact_fp64_energy(s0, g)
    cap = direct_solve_max_m if depth >= max_depth else max(direct_solve_max_m * 6, 2048)
    dom, m, used_k = connected_signature_domains(elite_np, g, target_max_domains=cap)
    if m <= 1 or m >= g.n:
        return s0.copy(), base_fp64, {"m": m, "levels": [m]}

    macro_g, intra_e = contract_sparse_graph(s0, dom, m, g)
    macro_g.to_device(device)
    levels = [m]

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
        best_tau = np.ones(m, dtype=np.float32)
        best_macro = base_fp64 - intra_e
        for start in range(0, total, min(total, 8192)):
            end = min(total, start + 8192)
            idx = torch.arange(start, end, device=device, dtype=torch.long)
            taus = 2.0 * (((idx.unsqueeze(1) >> shifts.unsqueeze(0)) & 1).to(torch.float32)) - 1.0
            scs = 0.5 * (taus * (taus @ J_m)).sum(dim=1) + (taus @ h_m)
            v_max, loc = scs.max(dim=0)
            if float(v_max.item()) > best_macro:
                best_macro = float(v_max.item())
                best_tau = taus[int(loc.item())].detach().cpu().numpy().copy()
    else:
        gen = torch.Generator(device=device).manual_seed(seed)
        B_m = 64 if m <= direct_solve_max_m else 96
        steps_m = 160 if m <= direct_solve_max_m else 240
        c0_m = 0.5 / max(1e-6, macro_g.frobenius_norm / math.sqrt(max(1, m)))
        xm = torch.rand((B_m, m), generator=gen, device=device, dtype=torch.float32) * 0.2 - 0.1
        ym = torch.rand((B_m, m), generator=gen, device=device, dtype=torch.float32) * 0.2 - 0.1
        xm[0] = 0.9
        ym[0] = 0.0
        bs_m, bsc_m = _pytorch_dsb_burst(macro_g, xm, ym, steps_m, c0_m)
        _, tidx = torch.topk(bsc_m, k=min(12, B_m))
        cands = torch.cat([torch.ones((1, m), device=device), bs_m[tidx]], dim=0)
        p_m, psc_m = sparse_1flip_polish(cands, macro_g, max_passes=25)
        p_m_np = p_m.detach().cpu().numpy()
        psc_m_np = psc_m.detach().cpu().numpy()
        best_tau = p_m_np[int(np.argmax(psc_m_np))].copy()
        best_me = exact_fp64_energy(best_tau, macro_g)

        if m > direct_solve_max_m and depth < max_depth:
            sub = select_diverse_elites(p_m_np, psc_m_np, k_elite=5, min_hamming_frac=0.02)
            if sub.shape[0] >= 2:
                rec_tau, rec_e, rec_info = rg_mdr_solve_recursive(
                    sub, macro_g, device, seed + 1009, depth=depth + 1, max_depth=max_depth, direct_solve_max_m=direct_solve_max_m
                )
                levels.extend(rec_info.get("levels", []))
                if rec_e > best_me + 1e-6:
                    best_tau = rec_tau

    s_lift = (s0 * best_tau[dom]).astype(np.float32)
    pol_t, _ = sparse_1flip_polish(torch.tensor(s_lift[None, :], device=device), g, max_passes=12)
    final_s = pol_t[0].detach().cpu().numpy().copy()
    final_e = exact_fp64_energy(final_s, g)
    if final_e < base_fp64:
        return s0.copy(), base_fp64, {"m": m, "levels": levels}
    return final_s, final_e, {"m": m, "levels": levels, "gain": round(final_e - base_fp64, 4)}


def _greedy_coloring(g: SparseIsingGraph) -> list[np.ndarray]:
    n = g.n
    indptr, indices = g.indptr, g.indices
    color = np.full(n, -1, dtype=np.int32)
    for start in range(n):
        if color[start] != -1:
            continue
        queue = [start]
        color[start] = 0
        head = 0
        while head < len(queue):
            u = queue[head]; head += 1
            for p in range(indptr[u], indptr[u + 1]):
                v = indices[p]
                if color[v] == -1:
                    used = {int(color[indices[q]]) for q in range(indptr[v], indptr[v + 1]) if color[indices[q]] != -1}
                    c = 0
                    while c in used:
                        c += 1
                    color[v] = c
                    queue.append(int(v))
    max_c = int(color.max()) + 1 if n > 0 else 0
    return [np.flatnonzero(color == c).astype(np.int64) for c in range(max_c)]


def _houdayer_icm_twin(s1: np.ndarray, s2: np.ndarray, g: SparseIsingGraph, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    diff = s1 != s2
    d_idx = np.flatnonzero(diff)
    if len(d_idx) == 0 or len(d_idx) == g.n:
        return s1, s2
    seed_v = int(d_idx[int(rng.integers(0, len(d_idx)))])
    cluster, visited = [], np.zeros(g.n, dtype=np.bool_)
    indptr, indices = g.indptr, g.indices
    stack = [seed_v]
    visited[seed_v] = True
    while stack:
        u = stack.pop()
        cluster.append(u)
        for p in range(indptr[u], indptr[u + 1]):
            v = indices[p]
            if diff[v] and not visited[v]:
                visited[v] = True
                stack.append(int(v))
    if 0 < len(cluster) < g.n:
        c_arr = np.array(cluster, dtype=np.int64)
        s1, s2 = s1.copy(), s2.copy()
        s1[c_arr] = -s1[c_arr]
        s2[c_arr] = -s2[c_arr]
    return s1, s2


# ---------------------------------------------------------------------------
# Public High-Level Solvers (Native CUDA PTX with Seamless PyTorch Fallback)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_pt_core(
    g: SparseIsingGraph,
    device: torch.device,
    budget_s: float,
    seed: int,
    *,
    kernels: NativeCudaKernels | None,
    use_4lrg: bool,
    n_temps: int = 64,
    rg_interval_s: float = 1.8,
    target_score: float | None = None,
) -> dict[str, Any]:
    g.to_device(device)
    n = g.n
    R = 2 * n_temps
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    use_native = (kernels is not None) and (g.nbr_idx_gpu is not None)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    colors_np = _greedy_coloring(g)
    avg_deg = float(2.0 * len(g.edges_w) / max(1, n))
    scale_e = float(np.mean(np.abs(g.edges_w)) * math.sqrt(max(1.0, avg_deg))) if len(g.edges_w) > 0 else 1.0
    betas_1 = np.geomspace(0.10 / max(scale_e, 1e-3), 7.50 / max(scale_e, 1e-3), n_temps).astype(np.float32)
    betas = torch.tensor(np.concatenate([betas_1, betas_1]), device=device, dtype=torch.float32).contiguous()

    if use_native:
        colors_t = [torch.tensor(c, device=device, dtype=torch.int32).contiguous() for c in colors_np]
        ni32 = torch.tensor(g.nbr_idx_np, device=device, dtype=torch.int32).contiguous()
        nw32 = torch.tensor(g.nbr_w_np, device=device, dtype=torch.float32).contiguous()
        spins_nR = torch.where(torch.rand((n, R), generator=gen, device=device) < 0.5, 1.0, -1.0).to(torch.float32).contiguous()
        rng_st = torch.randint(1, 2**31 - 1, (n, R), generator=gen, device=device, dtype=torch.int32).contiguous()
        energies_R = torch.zeros(R, device=device, dtype=torch.float32)
        sweeps_per_block = 200
    else:
        color_packs = [
            (torch.tensor(c, device=device, dtype=torch.long),
             torch.tensor(g.nbr_idx_np[c], device=device, dtype=torch.long),
             torch.tensor(g.nbr_w_np[c], device=device, dtype=torch.float32))
            for c in colors_np
        ]
        spins_Rn = torch.where(torch.rand((R, n), generator=gen, device=device) < 0.5, 1.0, -1.0).to(torch.float32).contiguous()
        sweeps_per_block = 20

    best_score, best_spin = -1e30, None
    elite_s: list[np.ndarray] = []
    elite_e: list[float] = []
    total_sweeps = 0
    rg_gains, rg_gain_sum = 0, 0.0
    parity = 0
    hit_s: float | None = None
    next_rg_t = rg_interval_s

    while True:
        if use_native:
            for _ in range(sweeps_per_block):
                for c_t in colors_t:
                    kernels.pt_color_sweep(spins_nR, c_t, ni32, nw32, betas, rng_st)
            kernels.sparse_energy(spins_nR, ni32, nw32, energies_R)
            scores = energies_R
        else:
            for _ in range(sweeps_per_block):
                for c_t, ni_t, nw_t in color_packs:
                    loc_h = (spins_Rn[:, ni_t] * nw_t.unsqueeze(0)).sum(dim=2)
                    s_c = spins_Rn[:, c_t]
                    delta = -2.0 * s_c * loc_h
                    u = torch.rand(delta.shape, generator=gen, device=device, dtype=torch.float32)
                    acc = (delta >= 0.0) | (u < torch.exp(torch.clamp(betas.unsqueeze(1) * delta, max=0.0)))
                    spins_Rn[:, c_t] = torch.where(acc, -s_c, s_c)
            scores = _sparse_score(spins_Rn, g)
        total_sweeps += sweeps_per_block

        cur_max, cur_idx = scores.max(dim=0)
        if float(cur_max.item()) > best_score:
            idx_i = int(cur_idx.item())
            cand = (spins_nR[:, idx_i] if use_native else spins_Rn[idx_i]).detach().cpu().numpy().copy()
            c_fp64 = exact_fp64_energy(cand, g)
            if c_fp64 > best_score:
                best_score, best_spin = c_fp64, cand
                elite_s.append(cand.copy()); elite_e.append(c_fp64)
                if target_score is not None and hit_s is None and best_score >= target_score - 1e-4:
                    torch.cuda.synchronize(device); hit_s = time.perf_counter() - t0; break

        sc_cpu = scores.detach().cpu().numpy()
        swap_pairs = []
        for chain in (0, 1):
            base = chain * n_temps
            for t_i in range(parity, n_temps - 1, 2):
                r1, r2 = base + t_i, base + t_i + 1
                la = (betas_1[t_i] - betas_1[t_i + 1]) * (sc_cpu[r2] - sc_cpu[r1])
                if la >= 0.0 or rng.random() < math.exp(max(la, -50.0)):
                    swap_pairs.append((r1, r2))
                    sc_cpu[r1], sc_cpu[r2] = sc_cpu[r2], sc_cpu[r1]
        parity ^= 1
        if swap_pairs:
            perm = list(range(R))
            for r1, r2 in swap_pairs:
                perm[r1], perm[r2] = perm[r2], perm[r1]
            pt = torch.tensor(perm, device=device, dtype=torch.long)
            if use_native:
                spins_nR = spins_nR[:, pt].contiguous()
            else:
                spins_Rn = spins_Rn[pt].contiguous()

        if (total_sweeps // sweeps_per_block) % 4 == 0:
            sel_t = list(range(n_temps // 2, n_temps, 4))
            sel_c = sel_t + [t + n_temps for t in sel_t]
            sub = (spins_nR[:, sel_c].T if use_native else spins_Rn[sel_c]).detach().cpu().numpy()
            mh = len(sel_t)
            chg = []
            for j in range(mh):
                ns1, ns2 = _houdayer_icm_twin(sub[j], sub[mh + j], g, rng)
                if ns1 is not sub[j]:
                    sub[j], sub[mh + j] = ns1, ns2
                    chg.extend([j, mh + j])
            if chg:
                ucols = [sel_c[j] for j in chg]
                if use_native:
                    spins_nR[:, ucols] = torch.tensor(sub[chg].T, device=device, dtype=torch.float32)
                else:
                    spins_Rn[ucols] = torch.tensor(sub[chg], device=device, dtype=torch.float32)

        now_s = time.perf_counter() - t0
        if use_4lrg and now_s >= next_rg_t and now_s < budget_s - 0.30:
            next_rg_t = now_s + rg_interval_s
            _, top_c = torch.topk(scores, k=12)
            cand_Bn = (spins_nR[:, top_c].T if use_native else spins_Rn[top_c]).contiguous()
            p_sp, _ = sparse_1flip_polish(cand_Bn, g, max_passes=25)
            for row in p_sp.detach().cpu().numpy():
                sc_p = exact_fp64_energy(row, g)
                if sc_p > best_score:
                    best_score, best_spin = sc_p, row.copy()
                elite_s.append(row.copy()); elite_e.append(sc_p)
            if len(elite_e) > 40:
                oi = np.argsort(elite_e)[::-1][:40]
                elite_s = [elite_s[i] for i in oi]; elite_e = [elite_e[i] for i in oi]
            if len(elite_s) >= 3:
                div = select_diverse_elites(np.stack(elite_s), np.array(elite_e, dtype=np.float64), k_elite=5, min_hamming_frac=0.02)
                if div.shape[0] >= 2:
                    before = best_score
                    sn, scn, _ = rg_mdr_solve_recursive(div, g, device, seed + total_sweeps, depth=0, max_depth=3)
                    if scn > before + 1e-5:
                        rg_gains += 1; rg_gain_sum += (scn - before)
                        best_score, best_spin = scn, sn
                        elite_s.insert(0, sn.copy()); elite_e.insert(0, scn)
                        inj = torch.tensor(sn, device=device, dtype=torch.float32)
                        if use_native:
                            spins_nR[:, n_temps - 1] = inj
                        else:
                            spins_Rn[n_temps - 1] = inj
                        if target_score is not None and hit_s is None and best_score >= target_score - 1e-4:
                            torch.cuda.synchronize(device); hit_s = time.perf_counter() - t0; break

        torch.cuda.synchronize(device)
        if time.perf_counter() - t0 >= budget_s:
            break

    if best_spin is not None and hit_s is None:
        ps, _ = sparse_1flip_polish(torch.tensor(best_spin[None, :], device=device), g, max_passes=40)
        p_s = ps[0].detach().cpu().numpy().copy()
        p_e = exact_fp64_energy(p_s, g)
        if p_e > best_score:
            best_score, best_spin = p_e, p_s
            if target_score is not None and best_score >= target_score - 1e-4:
                torch.cuda.synchronize(device); hit_s = time.perf_counter() - t0

    torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    return {
        "method": "pt_icm_4lrg" if use_4lrg else "pure_pt_icm",
        "backend": f"native_cuda_{kernels.sm_arch}" if use_native else "pytorch_sparse",
        "best_fp64": exact_fp64_energy(best_spin, g),
        "wall_s": round(wall, 3),
        "hit_target_s": round(hit_s, 3) if hit_s is not None else None,
        "replica_sweeps_millions": round(total_sweeps * R / 1e6, 3),
        "rg_gains": rg_gains,
        "rg_gain_sum": round(rg_gain_sum, 4),
    }


def run_pt_icm(g: SparseIsingGraph, device: torch.device, budget_s: float, seed: int, *, kernels: NativeCudaKernels | None = None, target_score: float | None = None) -> dict[str, Any]:
    return _run_pt_core(g, device, budget_s, seed, kernels=kernels, use_4lrg=False, target_score=target_score)


def run_pt_icm_4lrg(g: SparseIsingGraph, device: torch.device, budget_s: float, seed: int, *, kernels: NativeCudaKernels | None = None, rg_interval_s: float = 1.8, target_score: float | None = None) -> dict[str, Any]:
    return _run_pt_core(g, device, budget_s, seed, kernels=kernels, use_4lrg=True, rg_interval_s=rg_interval_s, target_score=target_score)


@torch.no_grad()
def run_dsb_arm(
    g: SparseIsingGraph,
    device: torch.device,
    budget_s: float,
    seed: int,
    *,
    kernels: NativeCudaKernels | None = None,
    max_depth: int = 3,
    use_rg: bool = True,
    batch: int = 128,
    ramp_steps: int = 1200,
    target_score: float | None = None,
) -> dict[str, Any]:
    """Sparse GPU Discrete Simulated Bifurcation + 4L-RG (or 1L-MDR ablation when max_depth=0)."""
    g.to_device(device)
    n = g.n
    gen = torch.Generator(device=device).manual_seed(seed)
    c0 = 0.5 / max(1e-6, g.frobenius_norm / math.sqrt(max(1, n)))
    use_native = (kernels is not None) and (g.nbr_idx_gpu is not None)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    if use_native:
        ni32 = torch.tensor(g.nbr_idx_np, device=device, dtype=torch.int32).contiguous()
        nw32 = torch.tensor(g.nbr_w_np, device=device, dtype=torch.float32).contiguous()
        energies_B = torch.zeros(batch, device=device, dtype=torch.float32)

    best_score, best_spin = -1e30, None
    pool_s: list[np.ndarray] = []
    pool_e: list[float] = []
    ramps, rg_gains, rg_gain_sum = 0, 0, 0.0
    hit_s: float | None = None

    while True:
        if use_native:
            x_nB = (torch.rand((n, batch), generator=gen, device=device) * 0.2 - 0.1).to(torch.float32).contiguous()
            y_nB = (torch.rand((n, batch), generator=gen, device=device) * 0.2 - 0.1).to(torch.float32).contiguous()
            s_a = torch.where(x_nB >= 0.0, 1.0, -1.0).contiguous()
            s_b = torch.empty_like(s_a)
            best_s_nB = s_a.clone()
            best_sc_B = kernels.sparse_energy(s_a, ni32, nw32, energies_B).clone()
            inv_st = 1.0 / ramp_steps
            for step in range(1, ramp_steps + 1):
                oma = 1.0 - step * inv_st
                if step & 1:
                    kernels.sparse_dsb_step(x_nB, y_nB, s_a, s_b, ni32, nw32, oma, c0)
                    cur_s = s_b
                else:
                    kernels.sparse_dsb_step(x_nB, y_nB, s_b, s_a, ni32, nw32, oma, c0)
                    cur_s = s_a
                if step % 64 == 0 or step == ramp_steps:
                    sc = kernels.sparse_energy(cur_s, ni32, nw32, energies_B)
                    imp = sc > best_sc_B
                    best_sc_B = torch.where(imp, sc, best_sc_B)
                    best_s_nB = torch.where(imp.unsqueeze(0), cur_s, best_s_nB)
            _, tidx = torch.topk(best_sc_B, k=min(8, batch))
            cand_Bn = best_s_nB[:, tidx].T.contiguous()
        else:
            x = torch.rand((batch, n), generator=gen, device=device) * 0.2 - 0.1
            y = torch.rand((batch, n), generator=gen, device=device) * 0.2 - 0.1
            bs, bsc = _pytorch_dsb_burst(g, x, y, ramp_steps, c0)
            _, tidx = torch.topk(bsc, k=min(8, batch))
            cand_Bn = bs[tidx].contiguous()
        ramps += 1

        p_sp, _ = sparse_1flip_polish(cand_Bn, g, max_passes=30)
        for row in p_sp.detach().cpu().numpy():
            sc_v = exact_fp64_energy(row, g)
            if sc_v > best_score:
                best_score, best_spin = sc_v, row.copy()
            pool_s.append(row.copy()); pool_e.append(sc_v)
        if len(pool_e) > 48:
            oi = np.argsort(pool_e)[::-1][:48]
            pool_s = [pool_s[i] for i in oi]; pool_e = [pool_e[i] for i in oi]

        if use_rg and len(pool_s) >= 4:
            e_arr, sc_arr = np.stack(pool_s), np.array(pool_e, dtype=np.float64)
            for k_sub in (5, 4):
                div = select_diverse_elites(e_arr, sc_arr, k_elite=k_sub)
                if div.shape[0] < 2:
                    continue
                before = best_score
                sn, scn, _ = rg_mdr_solve_recursive(div, g, device, seed + ramps * 37 + k_sub, depth=0, max_depth=max_depth)
                if scn > before + 1e-5:
                    rg_gains += 1; rg_gain_sum += (scn - before)
                    best_score, best_spin = scn, sn
                    pool_s.insert(0, sn.copy()); pool_e.insert(0, scn)

        if target_score is not None and hit_s is None and best_score >= target_score - 1e-4:
            torch.cuda.synchronize(device); hit_s = time.perf_counter() - t0; break
        torch.cuda.synchronize(device)
        if time.perf_counter() - t0 >= budget_s:
            break

    torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    return {
        "method": ("dsb_4lrg" if max_depth > 0 else "dsb_1l_mdr") if use_rg else "dsb_polish",
        "backend": f"native_cuda_{kernels.sm_arch}" if use_native else "pytorch_sparse",
        "best_fp64": exact_fp64_energy(best_spin, g),
        "wall_s": round(wall, 3),
        "hit_target_s": round(hit_s, 3) if hit_s is not None else None,
        "ramps": ramps,
        "rg_gains": rg_gains,
        "rg_gain_sum": round(rg_gain_sum, 4),
    }
