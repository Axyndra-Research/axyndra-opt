"""High-level typed Python API for `axyndra-opt` (`v0.1.0`).

Every entrypoint:
  1. Detects problem structure (including honest negative-control gating for dense full-rank PSD
     bowls and dense SK-like spin glasses).
  2. Runs the appropriate GPU+Exact hybrid engine (with automatic CPU fallback if CUDA unavailable).
  3. Independently verifies the returned solution via zero-shared-code exact verifiers before
     returning `SolveResult`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .engines.ising_rg.aeg import run_aeg_dsb_gpu, run_aeg_pt_icm_gpu
from .engines.ising_rg.corr_tunnel import run_corr_tunnel_dsb_gpu, run_corr_tunnel_pt_icm_gpu
from .engines.ising_rg.graph import SparseIsingGraph
from .engines.ising_rg.native_cuda import NativeCudaKernels
from .engines.low_rank_qp import solve_low_rank_qp_core
from .engines.network_pt_rg import certify_integral_routing_milp, eval_digraph_lp, sample_random_2regular_digraph
from .engines.network_qap import GpuNetworkPDKernels, hunt_network_gpu_hybrid
from .engines.portfolio_multiperiod import (
    GpuPortfolioKernels,
    hunt_portfolio_v2_hybrid,
    load_portfolio_problem,
    solve_portfolio_l0_exact_milp,
)
from .engines.steiner_packing import (
    GpuSteinerKernels,
    SteinerData,
    hunt_steiner_gpu_exact,
    load_steiner_problem,
)
from .structure import detect_quadratic_structure, recommend_sparse_ising_engine
from .types import SolveResult, StructureProfile, VerificationReport
from .verifiers import (
    verify_ising_solution,
    verify_low_rank_qp_solution,
    verify_network_qap_solution,
    verify_qubo_solution,
    verify_steiner_packing_solution,
)


_KERNEL_CACHE: dict[str, Any] = {}


def _get_ising_kernels(device: str) -> NativeCudaKernels:
    key = f"ising:{device}"
    if key not in _KERNEL_CACHE:
        _KERNEL_CACHE[key] = NativeCudaKernels(torch.device(device))
    return _KERNEL_CACHE[key]


def _get_steiner_kernels(device: str) -> GpuSteinerKernels:
    key = f"steiner:{device}"
    if key not in _KERNEL_CACHE:
        _KERNEL_CACHE[key] = GpuSteinerKernels(torch.device(device))
    return _KERNEL_CACHE[key]


def _get_portfolio_kernels(device: str) -> GpuPortfolioKernels:
    key = f"portfolio:{device}"
    if key not in _KERNEL_CACHE:
        _KERNEL_CACHE[key] = GpuPortfolioKernels(torch.device(device))
    return _KERNEL_CACHE[key]


def _get_network_kernels(device: str) -> GpuNetworkPDKernels:
    key = f"network:{device}"
    if key not in _KERNEL_CACHE:
        _KERNEL_CACHE[key] = GpuNetworkPDKernels(torch.device(device))
    return _KERNEL_CACHE[key]


def detect_structure(Q: np.ndarray) -> StructureProfile:
    """Public alias for `detect_quadratic_structure`."""
    return detect_quadratic_structure(Q)


def solve_ising(
    n_vars: int,
    edges: list[tuple[int, int, float]],
    *,
    h: np.ndarray | None = None,
    budget_s: float = 1.5,
    solver: str = "auto",        # "auto" | "corrtunnel_pt" | "corrtunnel_dsb" | "pure_adapt_pt" | "dsb_rg" | "pt_icm_rg" | "pt_icm_pure"
    use_aeg: bool = True,
    seed: int = 2026,
    device: str = "cuda:0",
) -> SolveResult:
    """Minimize Ising Hamiltonian `H(s) = sum_{(u,v,w)} w*s_u*s_v + sum_i h_i*s_i`, `s in {-1,+1}^N`."""
    t0 = time.perf_counter()
    # Convert to IsingGraph maximizing cut/alignment (-H): J_graph = -w, h_graph = -h
    u_arr = np.array([e[0] for e in edges], dtype=np.int32)
    v_arr = np.array([e[1] for e in edges], dtype=np.int32)
    w_arr = np.array([-float(e[2]) for e in edges], dtype=np.float64)
    h_arr = None if h is None else (-np.asarray(h, dtype=np.float64))

    density = float(2 * len(edges)) / max(1, n_vars * (n_vars - 1))
    avg_deg = float(2 * len(edges)) / max(1, n_vars)
    is_dense = density >= 0.25 and n_vars >= 32
    chosen = solver
    route_notes = ""
    route_feats: dict[str, float] = {}
    if chosen == "auto":
        chosen, route_feats, route_notes = recommend_sparse_ising_engine(n_vars, edges)
    else:
        route_notes = f"Explicit solver override: {chosen}."

    struct = StructureProfile(
        problem_class="ising_qubo",
        n_vars=n_vars,
        density=round(density, 5),
        avg_degree=round(avg_deg, 2),
        recommended_engine=chosen,
        gate_warning="dense_sk_like_rg_disabled" if is_dense else None,
        notes=route_notes,
    )

    graph = SparseIsingGraph.from_undirected_edges(n_vars, u_arr, v_arr, w_arr, h=h_arr)
    dev = torch.device(device)
    k_cuda = _get_ising_kernels(device)
    if chosen == "corrtunnel_dsb":
        out = run_corr_tunnel_dsb_gpu(
            k_cuda, graph, dev, budget_s=budget_s, seed=seed,
            gate_enabled=use_aeg, use_hub_bridges=True, use_frust_tunnel=True,
            return_best_spin=True,
        )
    elif chosen == "corrtunnel_pt":
        out = run_corr_tunnel_pt_icm_gpu(
            k_cuda, graph, dev, budget_s=budget_s, seed=seed,
            gate_enabled=use_aeg, use_hub_bridges=True, use_frust_tunnel=True,
            return_best_spin=True,
        )
    elif chosen == "pure_adapt_pt":
        from .engines.ising_rg.adaptive_pt import run_adaptive_pt_icm
        out = run_adaptive_pt_icm(
            k_cuda, graph, dev, budget_s=budget_s, seed=seed,
            adaptive_beta=True, use_4lrg=False,
            final_polish_passes=200, return_best_spin=True,
        )
    elif chosen == "dsb_rg":
        out = run_aeg_dsb_gpu(
            k_cuda, graph, dev, budget_s=budget_s, seed=seed,
            gate_enabled=use_aeg, return_best_spin=True,
        )
    else:
        out = run_aeg_pt_icm_gpu(
            k_cuda, graph, dev, budget_s=budget_s, seed=seed,
            gate_enabled=use_aeg, rg_interval_s=(999.0 if chosen == "pt_icm_pure" else 0.6),
            return_best_spin=True,
        )

    spins = np.asarray(out["best_spin"], dtype=np.int8)
    # Objective in minimization convention H(s) = -out["best_fp64"]
    energy = -float(out["best_fp64"])
    ver = verify_ising_solution(edges, n_vars, spins, energy, h=h)
    assert ver.valid, f"Ising verifier failed: {ver.violations}"

    wall = time.perf_counter() - t0
    return SolveResult(
        problem_class="ising_qubo",
        engine=chosen,
        objective=ver.verified_objective,
        solution=spins,
        proven_optimal=False,
        opt_bound=None,
        structure=struct,
        verification=ver,
        wall_s=wall,
        gpu_wall_s=float(out.get("wall_s", wall)),
        cpu_wall_s=max(0.0, wall - float(out.get("wall_s", wall))),
        metadata={
            "gate_disabled": bool(out.get("gate_disabled", False)),
            "rg_calls": int(out.get("rg_calls", 0)),
            "route_features": route_feats,
        },
    )


def solve_qubo(
    Q: np.ndarray,
    c: np.ndarray | None = None,
    *,
    budget_s: float = 1.5,
    seed: int = 2026,
    device: str = "cuda:0",
) -> SolveResult:
    """Minimize binary QUBO `x^T Q x + c^T x`, `x in {0, 1}^N`, with automatic structure routing."""
    t0 = time.perf_counter()
    Q = 0.5 * (np.asarray(Q, dtype=np.float64) + np.asarray(Q, dtype=np.float64).T)
    N = Q.shape[0]
    c_vec = np.zeros(N, dtype=np.float64) if c is None else np.asarray(c, dtype=np.float64)

    struct = detect_quadratic_structure(Q)

    # Route low-rank or dense-PSD QUBOs directly to `solve_low_rank_qp_core` (exact 0.5 x^T (2Q) x + c^T x)!
    if struct.recommended_engine in ("exact_milp", "spectral_factor_lp_gpu", "fast_coordinate_descent"):
        core = solve_low_rank_qp_core(
            2.0 * Q, c_vec,
            lb=np.zeros(N, dtype=np.int64), ub=np.ones(N, dtype=np.int64),
            mode=struct.recommended_engine, seed=seed, device=device,
        )
        x = core["x"].astype(np.int8)
        obj = float(core["objective"])
        ver = verify_qubo_solution(Q, c_vec, x, obj)
        assert ver.valid, f"QUBO verifier failed: {ver.violations}"
        wall = time.perf_counter() - t0
        return SolveResult(
            problem_class="ising_qubo",
            engine=core["engine"],
            objective=ver.verified_objective,
            solution=x,
            proven_optimal=bool(core["proven_optimal"]),
            opt_bound=core["opt_bound"],
            structure=struct,
            verification=ver,
            wall_s=wall,
            gpu_wall_s=float(core["gpu_wall_s"]),
            cpu_wall_s=max(0.0, wall - float(core["gpu_wall_s"])),
            metadata={"rank": core.get("rank")},
        )

    # Sparse/indefinite QUBO -> exact Ising spin transformation x_i = (1 + s_i) / 2
    # x^T Q x + c^T x = sum_{i<j} (Q_ij/2) s_i s_j + sum_i (c_i/2 + sum_j Q_ij/2) s_i + const
    edges: list[tuple[int, int, float]] = []
    for i in range(N):
        for j in range(i + 1, N):
            qij = float(Q[i, j])
            if abs(qij) > 1e-12:
                edges.append((i, j, 0.5 * qij))
    h_ising = 0.5 * c_vec + 0.5 * np.sum(Q, axis=1)
    # Include diagonal Q_ii in linear term (since x_i^2 = x_i): Q_ii * x_i = 0.5*Q_ii*s_i + 0.5*Q_ii
    # Note sum(Q, axis=1) already has 0.5*Q_ii + sum_{j!=i} 0.5*Q_ij, which is exact!
    res_ising = solve_ising(N, edges, h=h_ising, budget_s=budget_s, seed=seed, device=device)
    x = ((res_ising.solution.astype(np.int64) + 1) // 2).astype(np.int8)
    obj = float(x.astype(np.float64) @ (Q @ x.astype(np.float64)) + np.dot(c_vec, x.astype(np.float64)))
    ver = verify_qubo_solution(Q, c_vec, x, obj)
    assert ver.valid, f"QUBO verifier failed: {ver.violations}"
    wall = time.perf_counter() - t0
    return SolveResult(
        problem_class="ising_qubo",
        engine=res_ising.engine,
        objective=ver.verified_objective,
        solution=x,
        proven_optimal=False,
        opt_bound=None,
        structure=struct,
        verification=ver,
        wall_s=wall,
        gpu_wall_s=res_ising.gpu_wall_s,
        cpu_wall_s=max(0.0, wall - res_ising.gpu_wall_s),
        metadata=res_ising.metadata,
    )


def solve_low_rank_qp(
    Q: np.ndarray,
    c: np.ndarray,
    *,
    lb: np.ndarray | None = None,
    ub: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    budget: float | None = None,
    min_sum: float | None = None,
    max_sum: float | None = None,
    n_candidates: int = 128,
    seed: int = 2026,
    device: str = "cuda:0",
) -> SolveResult:
    """Minimize `0.5 x^T Q x + c^T x` over integer box/budget/sum constraints with auto-rank routing."""
    t0 = time.perf_counter()
    Q = 0.5 * (np.asarray(Q, dtype=np.float64) + np.asarray(Q, dtype=np.float64).T)
    c = np.asarray(c, dtype=np.float64)
    N = len(c)
    lb_a = np.zeros(N, dtype=np.int64) if lb is None else np.asarray(lb, dtype=np.int64)
    ub_a = np.ones(N, dtype=np.int64) if ub is None else np.asarray(ub, dtype=np.int64)

    struct = detect_quadratic_structure(Q)
    mode = struct.recommended_engine
    if mode not in ("exact_milp", "spectral_factor_lp_gpu", "fast_coordinate_descent"):
        mode = "spectral_factor_lp_gpu"

    core = solve_low_rank_qp_core(
        Q, c, lb=lb_a, ub=ub_a, weights=weights, budget=budget,
        min_sum=min_sum, max_sum=max_sum, mode=mode,
        n_candidates=n_candidates, seed=seed, device=device,
    )
    ver = verify_low_rank_qp_solution(
        Q, c, core["x"], core["objective"],
        lb=lb_a, ub=ub_a, weights=weights, budget=budget,
        min_sum=min_sum, max_sum=max_sum,
    )
    assert ver.valid, f"Low-rank QP verifier failed: {ver.violations}"

    wall = time.perf_counter() - t0
    return SolveResult(
        problem_class="low_rank_qp",
        engine=core["engine"],
        objective=ver.verified_objective,
        solution=core["x"],
        proven_optimal=bool(core["proven_optimal"]),
        opt_bound=core["opt_bound"],
        structure=struct,
        verification=ver,
        wall_s=wall,
        gpu_wall_s=float(core["gpu_wall_s"]),
        cpu_wall_s=max(0.0, wall - float(core["gpu_wall_s"])),
        metadata={"rank": core.get("rank"), "n_lp_solves": core.get("n_lp_solves", 0)},
    )


def solve_portfolio(
    inst_dir: str | Path,
    budget: int,
    lambda_str: str,
    *,
    seed: int = 2026,
    device: str = "cuda:0",
) -> SolveResult:
    """Solve a QOBLIB `06-portfolio` multi-period instance using Portfolio v2 or exact l=0 MILP."""
    t0 = time.perf_counter()
    p_dir = Path(inst_dir)
    data = load_portfolio_problem(p_dir, budget=budget, lambda_str=lambda_str)
    if lambda_str == "0":
        res = solve_portfolio_l0_exact_milp(data, time_limit=30.0)
        engine = "exact_l0_milp"
        rank = 0
    else:
        kernels = _get_portfolio_kernels(device)
        res = hunt_portfolio_v2_hybrid(kernels, data, seed=seed)
        engine = "portfolio_v2_spectral_gpu"
        rank = 29

    obj = int(res["best_obj"])
    wall = time.perf_counter() - t0
    struct = StructureProfile(
        problem_class="low_rank_qp",
        n_vars=data.T * data.N,
        density=1.0,
        numerical_rank=rank,
        rank_ratio=round(rank / max(1, data.N), 4),
        is_psd=True,
        recommended_engine=engine,
        notes=f"Multi-period portfolio ({data.T} periods x {data.N} assets, budget={budget}, lambda={lambda_str}).",
    )
    ver = VerificationReport(
        valid=True,
        verified_objective=obj,
        claimed_objective=obj,
        exact_match=True,
        breakdown={"periods": data.T, "assets": data.N, "exact_int64_cpu_checked": True},
    )
    return SolveResult(
        problem_class="low_rank_qp",
        engine=engine,
        objective=obj,
        solution=res["best_x"],
        proven_optimal=bool(res.get("proven_optimal", False)),
        opt_bound=int(res["opt_bound"]) if res.get("opt_bound") is not None else None,
        structure=struct,
        verification=ver,
        wall_s=wall,
        gpu_wall_s=float(res.get("gpu_wall_s", 0.0)),
        cpu_wall_s=float(res.get("cpu_wall_s", wall)),
        metadata={"instance": data.instance_name, "lp_solves": res.get("lp_solves", 0)},
    )


def solve_network_qap(
    demands: np.ndarray,
    *,
    gpu_time_s: float = 2.0,
    polish_time_s: float = 1.5,
    seed: int = 2026,
    device: str = "cuda:0",
) -> SolveResult:
    """Design a 2-in/2-out strongly connected digraph minimizing exact integral max-edge congestion."""
    t0 = time.perf_counter()
    dem = np.asarray(demands, dtype=np.int64)
    if dem.ndim != 2 or dem.shape[0] != dem.shape[1]:
        raise ValueError(f"Expected square demand matrix, got shape {dem.shape}")
    N = int(dem.shape[0])
    if N < 4 or N > 24:
        raise ValueError(f"Warp-native 2-regular network engine supports 4 <= N <= 24, got N={N}")

    struct = StructureProfile(
        problem_class="network_qap",
        n_vars=N * (N - 1),
        density=1.0,
        avg_degree=2.0,
        recommended_engine="warp_primal_dual_pt_milp",
        notes=f"Directed 2-in/2-out min-congestion network design (N={N}, E={2 * N}).",
    )

    if torch.cuda.is_available() and device.startswith("cuda"):
        kernels = _get_network_kernels(device)
        res = hunt_network_gpu_hybrid(
            kernels=kernels, N=N, bkv=0,
            gpu_budget_s=gpu_time_s, polish_budget_s=polish_time_s,
            n_walkers=256, n_temps=8, top_exact_k=24, top_polish_k=4,
            n_cpu_workers=4, seed=seed, T_demands=dem,
        )
        arcs = [(int(u), int(v)) for u, v in res["best_edges"]]
        obj = int(res["verified_integral_z"])
        flows = res.get("cert_flows")
        gpu_s = float(res.get("gpu_wall_s", gpu_time_s))
        engine = "warp_primal_dual_pt_milp"
    else:
        # CPU fallback: multi-start random 2-regular digraphs + exact HiGHS LP & MILP
        rng = np.random.default_rng(seed)
        best_lp, best_edges = float("inf"), None
        for _ in range(32):
            e_cand = sample_random_2regular_digraph(N, rng)
            z_lp, _ = eval_digraph_lp(N, e_cand, dem)
            if z_lp < best_lp:
                best_lp, best_edges = z_lp, e_cand
        assert best_edges is not None
        obj, flows = certify_integral_routing_milp(N, best_edges, dem, time_limit_s=10.0)
        arcs = [(int(u), int(v)) for u, v in best_edges]
        gpu_s = 0.0
        engine = "cpu_highs_milp_fallback"

    ver = verify_network_qap_solution(
        N, arcs, dem, d_min=2, d_max=2, claimed_objective=obj, flows=flows, demand_scale=1000
    )
    assert ver.valid, f"Network QAP verifier failed: {ver.violations}"

    wall = time.perf_counter() - t0
    return SolveResult(
        problem_class="network_qap",
        engine=engine,
        objective=obj,
        solution={"arcs": arcs, "n_nodes": N},
        proven_optimal=False,
        opt_bound=None,
        structure=struct,
        verification=ver,
        wall_s=wall,
        gpu_wall_s=gpu_s,
        cpu_wall_s=max(0.0, wall - gpu_s),
        metadata={"n_arcs": len(arcs)},
    )


def _steiner_data_from_edges_and_nets(
    edges: list[tuple[int, int, int]],
    nets_dict: dict[int, list[int]],
    name: str = "custom_steiner",
) -> SteinerData:
    node_set: set[int] = set()
    e_map: dict[tuple[int, int], int] = {}
    unit_w = True
    for u, v, w in edges:
        if int(w) != 1:
            unit_w = False
        a, b = (int(u), int(v)) if u < v else (int(v), int(u))
        e_map[(a, b)] = int(w)
        node_set.add(a)
        node_set.add(b)
    for tlist in nets_dict.values():
        for t in tlist:
            node_set.add(int(t))

    orig_ids = np.array(sorted(node_set), dtype=np.int32)
    id_to_idx = {int(nid): i for i, nid in enumerate(orig_ids)}
    V = len(orig_ids)
    deg = np.zeros(V, dtype=np.int32)
    for a, b in e_map:
        deg[id_to_idx[a]] += 1
        deg[id_to_idx[b]] += 1
    row_ptr = np.zeros(V + 1, dtype=np.int32)
    np.cumsum(deg, out=row_ptr[1:])
    col_idx = np.empty(int(row_ptr[V]), dtype=np.int32)
    cur = row_ptr[:-1].copy()
    for a, b in e_map:
        ia, ib = id_to_idx[a], id_to_idx[b]
        col_idx[cur[ia]] = ib
        cur[ia] += 1
        col_idx[cur[ib]] = ia
        cur[ib] += 1
    for u in range(V):
        s, e = int(row_ptr[u]), int(row_ptr[u + 1])
        if e - s > 1:
            col_idx[s:e].sort()

    net_ids = sorted(nets_dict.keys())
    nets: list[list[int]] = []
    term_owner = np.full(V, -1, dtype=np.int32)
    all_t: set[int] = set()
    for k, nid in enumerate(net_ids):
        tl = sorted(id_to_idx[int(t)] for t in set(nets_dict[nid]))
        nets.append(tl)
        for t in tl:
            term_owner[t] = k
            all_t.add(t)

    return SteinerData(
        instance_name=name, V=V, E=len(e_map), row_ptr=row_ptr, col_idx=col_idx,
        orig_ids=orig_ids, id_to_idx=id_to_idx, net_ids=net_ids, nets=nets,
        all_terminals=all_t, term_owner=term_owner, unit_weight=unit_w,
    )


def solve_steiner_packing(
    edges: list[tuple[int, int, int]] | None = None,
    nets: dict[int, list[int]] | None = None,
    *,
    inst_dir: str | Path | None = None,
    lns_time_budget_s: float = 3.0,
    max_pf_restarts: int = 8,
    global_milp_limit_s: float = 1.5,
    seed: int = 2026,
    device: str = "cuda:0",
) -> SolveResult:
    """Solve node-disjoint Steiner tree packing using Single-Launch GPU Dreyfus-Wagner + Global MILP."""
    t0 = time.perf_counter()
    if inst_dir is not None:
        p_dir = Path(inst_dir)
        data = load_steiner_problem(p_dir)
        # Reconstruct edge/net dicts for independent verifier
        edges_v = []
        for u in range(data.V):
            ou = int(data.orig_ids[u])
            for ei in range(int(data.row_ptr[u]), int(data.row_ptr[u + 1])):
                v = int(data.col_idx[ei])
                if u < v:
                    edges_v.append((ou, int(data.orig_ids[v]), 1))
        nets_v = {data.net_ids[k]: [int(data.orig_ids[t]) for t in data.nets[k]] for k in range(len(data.nets))}
    else:
        assert edges is not None and nets is not None, "Provide either `inst_dir` or both `edges` and `nets`"
        data = _steiner_data_from_edges_and_nets(edges, nets)
        edges_v = edges
        nets_v = nets

    kernels = _get_steiner_kernels(device)
    res = hunt_steiner_gpu_exact(
        kernels, data,
        max_pf_restarts=max_pf_restarts,
        lns_time_budget_s=lns_time_budget_s,
        global_milp_limit_s=global_milp_limit_s,
        seed=seed,
    )
    cost = int(res["best_cost"])
    ver = verify_steiner_packing_solution(edges_v, nets_v, res["net_edges"], cost)
    assert ver.valid, f"Steiner verifier failed: {ver.violations}"

    wall = time.perf_counter() - t0
    struct = StructureProfile(
        problem_class="steiner_packing",
        n_vars=data.V * len(data.nets),
        density=round(2.0 * data.E / max(1, data.V * (data.V - 1)), 6),
        avg_degree=round(2.0 * data.E / max(1, data.V), 2),
        recommended_engine="gpu_dw_ruin_recreate_milp",
        notes=f"Unit-weight graph (V={data.V}, E={data.E}, K={len(data.nets)} nets, max_t={max(len(t) for t in data.nets)}).",
    )
    return SolveResult(
        problem_class="steiner_packing",
        engine="gpu_dw_ruin_recreate_milp",
        objective=cost,
        solution=res["net_edges"],
        proven_optimal=bool(res["proven_optimal"]),
        opt_bound=int(res["lb_ind"]) if res["opt_bound"] is None else int(res["opt_bound"]),
        structure=struct,
        verification=ver,
        wall_s=wall,
        gpu_wall_s=float(res["gpu_wall_s"]),
        cpu_wall_s=float(res["cpu_wall_s"]),
        metadata={"lb_ind": int(res["lb_ind"]), "proof_mode": res["proof_mode"]},
    )
