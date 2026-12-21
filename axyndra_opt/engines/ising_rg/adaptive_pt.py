"""Katzgraber-Trebst-Huse-Troyer (2006) Feedback-Optimized Adaptive Parallel Tempering +
Houdayer ICM on Native CUDA C++ PTX Kernels, with Optional 4L-RG Collective Tunneling.

References:
  - Katzgraber, Trebst, Huse, Troyer (2006), "Feedback-optimized parallel tempering
    Monte Carlo", J. Stat. Mech. P03018.
  - Bittner, Nussbaumer, Janke (2008), "Make life simple: unleash the full power of the
    parallel tempering algorithm", Phys. Rev. Lett. 101, 130603.
  - Houdayer (2001) & Zhu, Ochoa, Katzgraber (2015), Isoenergetic Cluster Moves (PT+ICM).

All three experimental arms (`static_pt_icm`, `adaptive_pt_icm`, `adaptive_pt_icm_4lrg`)
execute the EXACT same fused `sm_89` CUDA C++ sweep/energy kernels, identical twin-chain
ICM schedule, and strict full wall-clock accounting.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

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


def katzgraber_update_betas(
    betas_1: np.ndarray,
    swap_accepts: np.ndarray,
    swap_attempts: np.ndarray,
    n_up: np.ndarray,
    n_down: np.ndarray,
    mean_energies: np.ndarray | None = None,
    *,
    damping: float = 0.60,
) -> np.ndarray:
    """Compute feedback-optimized inverse-temperature ladder on fixed [beta_min, beta_max].

    Combines:
      1. Predescu (2004) / Katzgraber (2006) exact thermodynamic-length metric:
         dL_i = sqrt(max(E_{i+1} - E_i, eps) * d_beta_i)
         Because -<log p_acc(i)> = d_beta_i * (E_{i+1} - E_i) = (dL_i)^2, placing betas at
         equal quantiles of L(beta) equalizes adjacent swap rates across the entire ladder
         WITHOUT clipping/saturating when p_acc -> 0 at large n (n = 15k..65k)!
      2. When `mean_energies` is not supplied, falls back to smoothed swap acceptance rate
         dL_i = sqrt(-log(clip(p_i, 1e-3, 0.985))).
      3. Katzgraber-Trebst-Huse-Troyer (2006) up/down flow feedback:
         where boundary-labeled replicas complete round-trips between T_min and T_max,
         dL_ktht(i) = sqrt(|f_{i+1} - f_i|) concentrates knots at the spin-glass bottleneck.
    Endpoints beta[0] and beta[-1] are strictly preserved; output is strictly increasing.
    """
    m = len(betas_1)
    if m <= 2:
        return betas_1.copy()

    b = betas_1.astype(np.float64)
    db = np.maximum(np.diff(b), 1e-9)  # (m - 1,)

    # 1. Exact thermodynamic length element dL_i = sqrt(d_beta_i * dE_i)
    if mean_energies is not None and len(mean_energies) == m:
        # Enforce monotone non-decreasing mean energy E(beta) (since maximizing H(s) -> colder = higher E)
        e_mono = np.maximum.accumulate(mean_energies.astype(np.float64))
        de = np.maximum(np.diff(e_mono), 1e-3 * max(1.0, float(e_mono[-1] - e_mono[0]) / m))
        dl_thermo = np.sqrt(de * db)
    else:
        p_acc = (swap_accepts.astype(np.float64) + 0.5) / (swap_attempts.astype(np.float64) + 1.0)
        p_clip = np.clip(p_acc, 1e-3, 0.985)
        dl_thermo = np.sqrt(-np.log(p_clip))
    dl_thermo = np.maximum(dl_thermo, 1e-9)
    dl_thermo /= np.sum(dl_thermo)

    # 2. KTHT (2006) up/down fraction gradient where labeled flow exists
    tot_lbl = n_up.astype(np.float64) + n_down.astype(np.float64)
    valid_nodes = tot_lbl >= 4.0
    if np.count_nonzero(valid_nodes) >= max(4, m // 3):
        f = np.full(m, np.nan, dtype=np.float64)
        f[valid_nodes] = n_up[valid_nodes] / tot_lbl[valid_nodes]
        f[0] = 1.0
        f[-1] = 0.0
        known = np.flatnonzero(~np.isnan(f))
        f_interp = np.interp(np.arange(m, dtype=np.float64), known.astype(np.float64), f[known])
        f_mono = np.minimum.accumulate(f_interp)
        df = np.maximum(f_mono[:-1] - f_mono[1:], 1e-6)
        dl_ktht = np.sqrt(df)
        dl_ktht /= np.sum(dl_ktht)
        ktht_w = 0.5 * (np.count_nonzero(valid_nodes) / float(m))
        mass = (1.0 - ktht_w) * dl_thermo + ktht_w * dl_ktht
    else:
        mass = dl_thermo

    # Build normalized cumulative thermodynamic length on current beta knots
    mass = np.maximum(mass, 1e-9)
    cdf_target = np.zeros(m, dtype=np.float64)
    cdf_target[1:] = np.cumsum(mass) / np.sum(mass)

    # Dampen toward current uniform-index CDF to avoid oscillation
    cdf_cur = np.linspace(0.0, 1.0, m)
    cdf_blend = (1.0 - damping) * cdf_cur + damping * cdf_target
    cdf_blend[0] = 0.0
    cdf_blend[-1] = 1.0

    # Invert monotone CDF in log-beta space for smooth multiplicative resolution across decades!
    log_b = np.log(np.maximum(b, 1e-12))
    q_grid = np.linspace(0.0, 1.0, m)
    b_new = np.exp(np.interp(q_grid, cdf_blend, log_b))
    b_new[0] = b[0]
    b_new[-1] = b[-1]

    # Strict monotonicity guard with minimum positive spacing
    min_gap = 1e-5 * (b[-1] - b[0]) / m
    for i in range(1, m - 1):
        if b_new[i] <= b_new[i - 1] + min_gap:
            b_new[i] = b_new[i - 1] + min_gap
    for i in range(m - 2, 0, -1):
        if b_new[i] >= b_new[i + 1] - min_gap:
            b_new[i] = b_new[i + 1] - min_gap

    return b_new.astype(np.float32)


@torch.no_grad()
def run_native_cuda_pt_icm_unified(
    k: NativeCudaKernels,
    g: SparseIsingGraph,
    device: torch.device,
    budget_s: float,
    seed: int,
    *,
    adaptive_beta: bool = False,
    use_4lrg: bool = False,
    rg_solver: Callable[..., tuple[np.ndarray, float, dict[str, Any]]] | None = None,
    rg_should_skip: Callable[[], bool] | None = None,
    n_temps: int = 64,
    sweeps_per_block: int = 200,
    rg_interval_s: float = 1.6,
    adapt_epochs: int = 4,
    adapt_budget_frac: float = 0.25,
    target_score: float | None = None,
    rg_k_elite: int = 5,
    return_best_spin: bool = False,
    beta_scale_mode: str = "mean",
    final_polish_passes: int = 40,
) -> dict[str, Any]:
    """Unified Native CUDA C++ 128-Replica PT+ICM runner supporting:
      - `adaptive_beta=False, use_4lrg=False` -> `static_pt_icm`
      - `adaptive_beta=True,  use_4lrg=False` -> `adaptive_pt_icm` (Katzgraber 2006)
      - `adaptive_beta=True,  use_4lrg=True`  -> `adaptive_pt_icm_4lrg`
      - `adaptive_beta=False, use_4lrg=True`  -> `static_pt_icm_4lrg`
    """
    g.to_device(device)
    n = g.n
    R = 2 * n_temps
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    if use_4lrg and rg_solver is None:
        raise ValueError("rg_solver must be provided when use_4lrg=True")

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    colors = [torch.tensor(c, device=device, dtype=torch.int32).contiguous() for c in greedy_graph_coloring_csr(g)]
    use_csr_h = (g.max_deg > 256) or bool(np.any(g.h_np != 0.0))
    if use_csr_h:
        indptr_i32 = torch.tensor(g.indptr, device=device, dtype=torch.int32).contiguous()
        indices_i32 = torch.tensor(g.indices, device=device, dtype=torch.int32).contiguous()
        weights_f32 = torch.tensor(g.weights, device=device, dtype=torch.float32).contiguous()
        h_f32 = torch.tensor(g.h_np, device=device, dtype=torch.float32).contiguous()
        ni32 = nw32 = None
    else:
        indptr_i32 = indices_i32 = weights_f32 = h_f32 = None
        ni32 = torch.tensor(g.nbr_idx_np, device=device, dtype=torch.int32).contiguous()
        nw32 = torch.tensor(g.nbr_w_np, device=device, dtype=torch.float32).contiguous()

    avg_deg = float(2.0 * len(g.edges_w) / max(1, n))
    if beta_scale_mode == "quantile" and len(g.edges_w) > 0:
        # Handle power-law / heavy-tailed degree graphs (e.g., QOBLIB social networks)
        deg = np.diff(g.indptr).astype(np.float64)
        mean_w = float(np.mean(np.abs(g.edges_w)))
        site_scale = np.maximum(mean_w * np.sqrt(np.maximum(deg, 1.0)), np.abs(g.h_np.astype(np.float64)))
        q25 = float(np.percentile(site_scale, 25))
        q85 = float(np.percentile(site_scale, 85))
        beta_min = 0.08 / max(q85, 0.5)
        beta_max = 7.50 / max(min(q25, 2.0), 0.5)
    else:
        scale_j = float(np.mean(np.abs(g.edges_w)) * math.sqrt(max(1.0, avg_deg))) if len(g.edges_w) > 0 else 1.0
        scale_h = float(np.mean(np.abs(g.h_np))) if bool(np.any(g.h_np != 0.0)) else 0.0
        scale_e = max(scale_j, scale_h, 1e-3)
        beta_min = 0.10 / scale_e
        beta_max = 7.50 / scale_e
    betas_1 = np.geomspace(beta_min, beta_max, n_temps).astype(np.float32)
    betas = torch.tensor(np.concatenate([betas_1, betas_1]), device=device, dtype=torch.float32).contiguous()

    spins_nR = torch.where(
        torch.rand((n, R), generator=gen, device=device) < 0.5,
        torch.ones((n, R), device=device, dtype=torch.float32),
        -torch.ones((n, R), device=device, dtype=torch.float32),
    ).contiguous()
    rng_st = torch.randint(1, 2**31 - 1, (n, R), generator=gen, device=device, dtype=torch.int32).contiguous()
    energies_R = torch.zeros(R, device=device, dtype=torch.float32)

    # Katzgraber (2006) walker flow labels: +1 = heading hot->cold (up), -1 = cold->hot (down), 0 = unlabeled
    walker_dir = np.zeros(R, dtype=np.int8)
    walker_dir[0] = 1
    walker_dir[n_temps] = 1
    walker_dir[n_temps - 1] = -1
    walker_dir[2 * n_temps - 1] = -1

    # Epoch accumulators for adaptive feedback + overall post-burn-in diagnostics
    ep_accepts = np.zeros(n_temps - 1, dtype=np.int64)
    ep_attempts = np.zeros(n_temps - 1, dtype=np.int64)
    ep_up = np.zeros(n_temps, dtype=np.int64)
    ep_down = np.zeros(n_temps, dtype=np.int64)
    ep_energy_sum = np.zeros(n_temps, dtype=np.float64)
    ep_energy_cnt = 0

    post_accepts = np.zeros(n_temps - 1, dtype=np.int64)
    post_attempts = np.zeros(n_temps - 1, dtype=np.int64)
    init_acc_stats: dict[str, float] | None = None

    # Geometric adaptation timestamps inside [0, adapt_budget_frac * budget_s]
    adapt_total_s = adapt_budget_frac * budget_s
    # e.g., for 4 epochs: cumulative fractions [0.12, 0.28, 0.56, 1.0] * adapt_total_s
    adapt_times = [adapt_total_s * frac for frac in np.geomspace(0.15, 1.0, max(1, adapt_epochs))]
    adapt_idx = 0
    beta_updates = 0
    round_trips = 0

    best_score = -1e30
    best_spin = None
    elite_pool_s: list[np.ndarray] = []
    elite_pool_e: list[float] = []

    total_sweeps = 0
    pt_swaps = 0
    icm_moves = 0
    rg_calls = 0
    rg_gains = 0
    rg_gain_sum = 0.0
    rg_time_s = 0.0
    perc_ratios: list[float] = []
    parity = 0
    hit_target_s: float | None = None
    next_rg_t = rg_interval_s

    while True:
        for _ in range(sweeps_per_block):
            if use_csr_h:
                for c_t in colors:
                    k.pt_color_sweep_csr_h(spins_nR, c_t, indptr_i32, indices_i32, weights_f32, h_f32, betas, rng_st)
            else:
                for c_t in colors:
                    k.pt_color_sweep(spins_nR, c_t, ni32, nw32, betas, rng_st)
        total_sweeps += sweeps_per_block

        if use_csr_h:
            k.sparse_energy_csr_h(spins_nR, indptr_i32, indices_i32, weights_f32, h_f32, energies_R)
        else:
            k.sparse_energy(spins_nR, ni32, nw32, energies_R)
        cur_max, cur_idx = energies_R.max(dim=0)
        if float(cur_max.item()) > best_score:
            cand_s = spins_nR[:, int(cur_idx.item())].detach().cpu().numpy().copy()
            cand_fp64 = exact_fp64_sparse_score(cand_s, g)
            if cand_fp64 > best_score:
                best_score = cand_fp64
                best_spin = cand_s
                elite_pool_s.append(cand_s.copy())
                elite_pool_e.append(cand_fp64)
                if target_score is not None and hit_target_s is None and best_score >= target_score - 1e-4:
                    torch.cuda.synchronize(device)
                    hit_target_s = time.perf_counter() - t0
                    break

        # Parallel Tempering replica exchange + swap-rate / KTHT flow telemetry
        sc_cpu = energies_R.detach().cpu().numpy()
        ep_energy_sum += 0.5 * (sc_cpu[:n_temps].astype(np.float64) + sc_cpu[n_temps:].astype(np.float64))
        ep_energy_cnt += 1
        swap_pairs = []
        in_post_phase = (not adaptive_beta) or (adapt_idx >= len(adapt_times))
        for chain in (0, 1):
            base = chain * n_temps
            for t_i in range(parity, n_temps - 1, 2):
                r1, r2 = base + t_i, base + t_i + 1
                ep_attempts[t_i] += 1
                if in_post_phase:
                    post_attempts[t_i] += 1
                log_acc = (betas_1[t_i] - betas_1[t_i + 1]) * (sc_cpu[r2] - sc_cpu[r1])
                if log_acc >= 0.0 or rng.random() < math.exp(max(log_acc, -50.0)):
                    swap_pairs.append((r1, r2))
                    sc_cpu[r1], sc_cpu[r2] = sc_cpu[r2], sc_cpu[r1]
                    walker_dir[r1], walker_dir[r2] = walker_dir[r2], walker_dir[r1]
                    ep_accepts[t_i] += 1
                    if in_post_phase:
                        post_accepts[t_i] += 1
                    pt_swaps += 1
        parity ^= 1

        # Update KTHT up/down boundary labels and histograms
        for chain in (0, 1):
            base = chain * n_temps
            if walker_dir[base] == -1:
                round_trips += 1
            walker_dir[base] = 1
            if walker_dir[base + n_temps - 1] == 1:
                round_trips += 1
            walker_dir[base + n_temps - 1] = -1
            c_dir = walker_dir[base : base + n_temps]
            ep_up += (c_dir == 1)
            ep_down += (c_dir == -1)

        if swap_pairs:
            perm = list(range(R))
            for r1, r2 in swap_pairs:
                perm[r1], perm[r2] = perm[r2], perm[r1]
            spins_nR = spins_nR[:, torch.tensor(perm, device=device, dtype=torch.long)].contiguous()

        # Katzgraber (2006) adaptive beta-ladder update during initial burn-in epochs
        now_s = time.perf_counter() - t0
        if adaptive_beta and adapt_idx < len(adapt_times) and now_s >= adapt_times[adapt_idx]:
            p_cur = ep_accepts / np.maximum(ep_attempts, 1)
            if init_acc_stats is None:
                init_acc_stats = {
                    "min": round(float(np.min(p_cur)), 4),
                    "median": round(float(np.median(p_cur)), 4),
                    "mean": round(float(np.mean(p_cur)), 4),
                    "std": round(float(np.std(p_cur)), 4),
                }
            mean_e = ep_energy_sum / max(1, ep_energy_cnt)
            betas_1 = katzgraber_update_betas(betas_1, ep_accepts, ep_attempts, ep_up, ep_down, mean_energies=mean_e)
            betas = torch.tensor(np.concatenate([betas_1, betas_1]), device=device, dtype=torch.float32).contiguous()
            ep_accepts.fill(0)
            ep_attempts.fill(0)
            ep_up.fill(0)
            ep_down.fill(0)
            ep_energy_sum.fill(0.0)
            ep_energy_cnt = 0
            adapt_idx += 1
            beta_updates += 1

        # Houdayer Isoenergetic Cluster Moves (ICM) across twin chains
        if (total_sweeps // sweeps_per_block) % 4 == 0:
            sel_temps = list(range(n_temps // 2, n_temps, 4))
            sel_cols = sel_temps + [t + n_temps for t in sel_temps]
            sub_cpu = spins_nR[:, sel_cols].T.detach().cpu().numpy()
            m_half = len(sel_temps)
            changed_local = []
            for j in range(m_half):
                ns1, ns2 = _houdayer_icm_twin_csr(sub_cpu[j], sub_cpu[m_half + j], g, rng)
                if ns1 is not sub_cpu[j]:
                    sub_cpu[j] = ns1
                    sub_cpu[m_half + j] = ns2
                    changed_local.extend([j, m_half + j])
                    icm_moves += 1
            if changed_local:
                upd_cols = [sel_cols[j] for j in changed_local]
                spins_nR[:, upd_cols] = torch.tensor(sub_cpu[changed_local].T, device=device, dtype=torch.float32)

        # Periodic 4L-RG Collective Tunneling (all time strictly charged inside budget_s!)
        now_s = time.perf_counter() - t0
        if use_4lrg and (rg_should_skip is None or not rg_should_skip()) and now_s >= next_rg_t and now_s < budget_s - 0.35:
            t_rg0 = time.perf_counter()
            next_rg_t = now_s + rg_interval_s
            rg_calls += 1
            _, top_cols = torch.topk(energies_R, k=12)
            cand_Bn = spins_nR[:, top_cols].T.contiguous()
            p_sp, _ = sparse_1flip_polish(cand_Bn, g, max_passes=25, mv_mode="csr")
            for row in p_sp.detach().cpu().numpy():
                sc_p = exact_fp64_sparse_score(row, g)
                if sc_p > best_score:
                    best_score = sc_p
                    best_spin = row.copy()
                elite_pool_s.append(row.copy())
                elite_pool_e.append(sc_p)
            if len(elite_pool_e) > 40:
                oi = np.argsort(elite_pool_e)[::-1][:40]
                elite_pool_s = [elite_pool_s[i] for i in oi]
                elite_pool_e = [elite_pool_e[i] for i in oi]

            if len(elite_pool_s) >= 3:
                div = select_diverse_elites(
                    np.stack(elite_pool_s, axis=0),
                    np.array(elite_pool_e, dtype=np.float64),
                    k_elite=rg_k_elite,
                    min_hamming_frac=0.02,
                )
                if div.shape[0] >= 2:
                    before = best_score
                    s_new, sc_new, rg_info = rg_solver(
                        div, g, device, seed=seed + rg_calls * 101, depth=0, max_depth=3, direct_solve_max_m=384, mv_mode="csr"
                    )
                    if isinstance(rg_info, dict) and "largest_dom_frac" in rg_info:
                        perc_ratios.append(float(rg_info["largest_dom_frac"]))
                    if sc_new > before + 1e-5:
                        rg_gains += 1
                        rg_gain_sum += (sc_new - before)
                        best_score = sc_new
                        best_spin = s_new
                        elite_pool_s.insert(0, s_new.copy())
                        elite_pool_e.insert(0, sc_new)
                        spins_nR[:, n_temps - 1] = torch.tensor(s_new, device=device, dtype=torch.float32)
                        if target_score is not None and hit_target_s is None and best_score >= target_score - 1e-4:
                            torch.cuda.synchronize(device)
                            hit_target_s = time.perf_counter() - t0
                            rg_time_s += time.perf_counter() - t_rg0
                            break
            rg_time_s += time.perf_counter() - t_rg0

        torch.cuda.synchronize(device)
        if time.perf_counter() - t0 >= budget_s:
            break

    # Final 1-flip polish on best state (identical for every arm)
    if best_spin is not None and hit_target_s is None:
        ps, _ = sparse_1flip_polish(
            torch.tensor(best_spin[None, :], device=device, dtype=torch.float32), g, max_passes=final_polish_passes, mv_mode="csr"
        )
        p_s = ps[0].detach().cpu().numpy().copy()
        p_fp64 = exact_fp64_sparse_score(p_s, g)
        if p_fp64 > best_score:
            best_score = p_fp64
            best_spin = p_s
            if target_score is not None and best_score >= target_score - 1e-4:
                torch.cuda.synchronize(device)
                hit_target_s = time.perf_counter() - t0

    torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    acc_src = post_accepts if np.sum(post_attempts) > 0 else ep_accepts
    att_src = post_attempts if np.sum(post_attempts) > 0 else ep_attempts
    p_fin = acc_src / np.maximum(att_src, 1)
    final_acc_stats = {
        "min": round(float(np.min(p_fin)), 4),
        "median": round(float(np.median(p_fin)), 4),
        "mean": round(float(np.mean(p_fin)), 4),
        "std": round(float(np.std(p_fin)), 4),
    }

    arm_name = ("adaptive" if adaptive_beta else "static") + "_pt_icm" + ("_4lrg" if use_4lrg else "")
    out: dict[str, Any] = {
        "method": arm_name,
        "best_fp64": exact_fp64_sparse_score(best_spin, g),
        "wall_s": round(wall, 3),
        "hit_target_s": round(hit_target_s, 3) if hit_target_s is not None else None,
        "total_sweeps": total_sweeps,
        "replica_sweeps_millions": round(total_sweeps * R / 1e6, 3),
        "pt_swaps": pt_swaps,
        "icm_moves": icm_moves,
        "beta_updates": beta_updates,
        "round_trips": round_trips,
        "init_swap_acc": init_acc_stats,
        "final_swap_acc": final_acc_stats,
        "rg_calls": rg_calls,
        "rg_gains": rg_gains,
        "rg_gain_sum": round(rg_gain_sum, 4),
        "rg_time_s": round(rg_time_s, 3),
        "mean_perc_ratio": round(float(np.mean(perc_ratios)), 5) if perc_ratios else None,
        "peak_vram_mib": round(peak_vram_mib, 1),
    }
    if return_best_spin and best_spin is not None:
        out["best_spin"] = best_spin.copy()
    return out


# v0.1 backward-compatible alias
run_adaptive_pt_icm = run_native_cuda_pt_icm_unified
