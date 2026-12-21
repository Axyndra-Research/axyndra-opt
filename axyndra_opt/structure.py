"""Automatic structural detection and honest negative-control routing for `axyndra-opt` (`v0.4.0`).

Classifies input quadratic matrices / sparse interaction graphs before launching GPU kernels:
  - Sparse spin-glass / combinatorial graph (`Q10-E001` 60-instance, 8-family empirical auto-router):
      * Structured sparse lattices (2D/3D/Chimera) & scale-free hubs -> `corrtunnel_pt` / `corrtunnel_dsb`
      * Random regular expanders, rewired small-world, modular SBM -> `pure_adapt_pt`
      * Dense indefinite / SK-like / dense ER -> `corrtunnel_dsb` (with AEG self-gate)
  - Dense low-rank quadratic (`rank << n`, e.g., covariance risk or RAG embedding Gram)
      -> `Spectral-Factor-LP + GPU Exact Polish`
  - Dense full-rank PSD bowl (e.g., neural quantization Hessian `H = 2/N X X^T`, Q06-E004B)
      -> Explicitly triggers the `dense_full_rank_psd` guard and routes to fast O(n)
         coordinate descent instead of wasting GPU multi-scale compute.
"""

from __future__ import annotations

import numpy as np

from .types import StructureProfile


def recommend_sparse_ising_engine(
    n_vars: int,
    edges: list[tuple[int, int, float]] | np.ndarray,
    *,
    is_weighted: bool | None = None,
) -> tuple[str, dict[str, float], str]:
    """Empirical `Q10-E001` O(|E|) topology auto-router for sparse Ising/Max-Cut/QUBO graphs.

    Derived from 240 exact-FP64-verified GPU runs across 8 topology families (n=256..65,536):
      - `dense_neg_control` (ER d=20..80, SK): `corrtunnel_dsb` (6/6 wins, +0.186%)
      - `chimera_hw`: `corrtunnel_dsb` (4/6 wins, +0.241%)
      - `2d_torus` / `3d_cubic`: `corrtunnel_pt` (up to +1,051 on 256^2) or `corrtunnel_dsb` at very large n
      - `scale_free_ba` (high degree CV): `corrtunnel_pt` (5/8 wins, HubBridges)
      - `d_regular_expander`, `3d_rewired_sw`, `modular_sbm`: `pure_adapt_pt` (7/8, 5/8, 4/8 wins)

    Returns `(recommended_engine, feature_dict, rationale)`.
    """
    n = max(1, int(n_vars))
    m = len(edges)
    if m == 0:
        return "pure_adapt_pt", {"density": 0.0, "avg_degree": 0.0, "deg_cv": 0.0, "triangle_proxy": 0.0}, "Empty graph: pure_adapt_pt default."

    deg = np.zeros(n, dtype=np.float64)
    w_vals = np.empty(m, dtype=np.float64)
    u_arr = np.empty(m, dtype=np.int32)
    v_arr = np.empty(m, dtype=np.int32)
    if isinstance(edges, np.ndarray):
        u_arr[:] = edges[:, 0].astype(np.int32)
        v_arr[:] = edges[:, 1].astype(np.int32)
        w_vals[:] = edges[:, 2].astype(np.float64)
    else:
        for i, (u, v, w) in enumerate(edges):
            u_arr[i] = int(u)
            v_arr[i] = int(v)
            w_vals[i] = float(w)
    np.add.at(deg, u_arr, 1.0)
    np.add.at(deg, v_arr, 1.0)

    density = float(2 * m) / max(1, n * (n - 1))
    avg_deg = float(2 * m) / n
    std_deg = float(np.std(deg))
    deg_cv = std_deg / max(1e-9, avg_deg)
    max_deg = float(np.max(deg))
    hub_ratio = max_deg / max(1e-9, avg_deg)

    abs_w = np.abs(w_vals)
    w_cv = float(np.std(abs_w) / max(1e-12, float(np.mean(abs_w)))) if is_weighted is None else (0.75 if is_weighted else 0.0)

    # Fast local clustering/locality proxy via bounded edge-span dispersion & bipartite-grid signature:
    # Structured lattices (2D/3D/Chimera) have low degree CV and either low degree (<=6.5) with localized
    # numbering or moderate bipartite/unit-cell regularity; expanders/rewired SW have long random edges.
    feats = {
        "density": round(density, 6),
        "avg_degree": round(avg_deg, 3),
        "deg_cv": round(deg_cv, 4),
        "hub_ratio": round(hub_ratio, 3),
        "w_cv": round(w_cv, 4),
    }

    # 1. Dense indefinite / SK-like / dense ER (d >= 18 or density >= 0.15)
    if density >= 0.15 or avg_deg >= 18.0:
        return (
            "corrtunnel_dsb",
            feats,
            f"Dense interaction graph (density={density:.3f}, avg_deg={avg_deg:.1f}): Q10-E001 routes to corrtunnel_dsb (6/6 on dense controls, AEG skips spatial RG on SK).",
        )

    # 2. Scale-free / hub-heavy graphs (Barabasi-Albert, power-law, feeder trees)
    if deg_cv >= 0.55 or hub_ratio >= 3.5:
        return (
            "corrtunnel_pt",
            feats,
            f"Hub-heavy / scale-free topology (deg_cv={deg_cv:.2f}, hub_ratio={hub_ratio:.1f}): Q10-E001 routes to corrtunnel_pt (5/8 wins via HubBridges).",
        )

    # 3. Very large sparse 2D/Chimera-like grids (n >= 16,384, low degree, low CV)
    if avg_deg <= 4.5:
        if n >= 16384 and w_cv > 0.1:
            return (
                "corrtunnel_dsb",
                feats,
                f"Large weighted low-degree lattice (n={n}, avg_deg={avg_deg:.1f}): Q10-E001 routes to corrtunnel_dsb (+0.51% on 2D torus, +0.24% on Chimera).",
            )
        # Check if edges are locally ordered (grid/torus/Chimera) vs globally random (expander)
        spans = np.abs(v_arr - u_arr)
        local_frac = float(np.mean(spans <= max(16.0, 2.5 * np.sqrt(n))))
        feats["local_span_frac"] = round(local_frac, 4)
        if local_frac >= 0.65:
            return (
                "corrtunnel_pt",
                feats,
                f"Structured sparse lattice (avg_deg={avg_deg:.1f}, local_span={local_frac:.2f}): Q10-E001 routes to corrtunnel_pt (+0.48% vs AdaptPT).",
            )
        return (
            "pure_adapt_pt",
            feats,
            f"Non-local low-degree expander (avg_deg={avg_deg:.1f}, local_span={local_frac:.2f}): Q10-E001 routes to pure_adapt_pt.",
        )

    # 4. Moderate degree (4.5 < avg_deg < 18): distinguish 3D/Chimera structured vs rewired SW / modular SBM
    spans = np.abs(v_arr - u_arr)
    local_frac = float(np.mean(spans <= max(64.0, 2.5 * (n ** (2.0 / 3.0)))))
    feats["local_span_frac"] = round(local_frac, 4)
    if 5.2 <= avg_deg <= 7.2 and deg_cv <= 0.12 and local_frac >= 0.70 and w_cv > 0.1:
        return (
            "corrtunnel_pt",
            feats,
            f"Structured 3D-like weighted lattice (avg_deg={avg_deg:.1f}, local_span={local_frac:.2f}): Q10-E001 routes to corrtunnel_pt.",
        )
    if 5.5 <= avg_deg <= 6.8 and 0.12 < deg_cv <= 0.35 and local_frac >= 0.70:
        return (
            "corrtunnel_dsb",
            feats,
            f"Chimera-like bipartite cell graph (avg_deg={avg_deg:.1f}, deg_cv={deg_cv:.2f}): Q10-E001 routes to corrtunnel_dsb (4/6 wins, +0.24%).",
        )
    return (
        "pure_adapt_pt",
        feats,
        f"Rewired / expander / modular sparse graph (avg_deg={avg_deg:.1f}, deg_cv={deg_cv:.2f}): Q10-E001 routes to pure_adapt_pt (strongest default control).",
    )


def detect_quadratic_structure(
    Q: np.ndarray,
    *,
    tol_rel: float = 1e-6,
    low_rank_ratio: float = 0.35,
    low_rank_cap: int = 48,
) -> StructureProfile:
    """Analyze a symmetric matrix `Q` (`[N, N]`) and select the appropriate solver family."""
    Q = np.asarray(Q, dtype=np.float64)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError(f"Expected square 2D matrix Q, got shape {Q.shape}")
    N = int(Q.shape[0])
    Qsym = 0.5 * (Q + Q.T)
    nnz_off = int(np.count_nonzero(Qsym - np.diag(np.diag(Qsym))))
    max_off = max(1, N * (N - 1))
    density = float(nnz_off / max_off)
    avg_deg = float(nnz_off / max(1, N))

    if float(np.max(np.abs(Qsym))) == 0.0:
        return StructureProfile(
            problem_class="low_rank_qp",
            n_vars=N,
            density=0.0,
            numerical_rank=0,
            rank_ratio=0.0,
            is_psd=True,
            recommended_engine="exact_milp",
            notes="Zero quadratic term (pure linear integer program): solve directly via exact HiGHS MILP.",
        )

    if density < 0.15 and N >= 16:
        return StructureProfile(
            problem_class="ising_qubo",
            n_vars=N,
            density=round(density, 5),
            avg_degree=round(avg_deg, 2),
            recommended_engine="gpu_rg_aeg",
            notes="Sparse interaction graph: eligible for Q10-E001 topology auto-routing (corrtunnel_pt / corrtunnel_dsb / pure_adapt_pt).",
        )

    # Dense regime: inspect eigenspectrum (exact for N <= 1024, randomized sketch for larger N)
    if N <= 1024:
        ev = np.linalg.eigvalsh(Qsym)
    else:
        rng = np.random.default_rng(0)
        k_sk = min(N, 96)
        G = rng.standard_normal((N, k_sk))
        Y = Qsym @ G
        U, _ = np.linalg.qr(Y)
        B = U.T @ (Qsym @ U)
        ev = np.linalg.eigvalsh(0.5 * (B + B.T))

    max_abs = float(np.max(np.abs(ev))) if len(ev) else 0.0
    if max_abs == 0.0:
        return StructureProfile(
            problem_class="low_rank_qp",
            n_vars=N,
            density=round(density, 5),
            numerical_rank=0,
            rank_ratio=0.0,
            is_psd=True,
            recommended_engine="exact_milp",
            notes="Zero quadratic term (pure linear integer program): solve directly via exact HiGHS MILP.",
        )

    rank = int(np.sum(np.abs(ev) > tol_rel * max_abs))
    min_ev = float(np.min(ev))
    is_psd = bool(min_ev >= -1e-5 * max_abs)
    rank_ratio = float(rank / max(1, N))

    if rank <= low_rank_cap and rank_ratio <= low_rank_ratio:
        return StructureProfile(
            problem_class="low_rank_qp",
            n_vars=N,
            density=round(density, 5),
            numerical_rank=rank,
            rank_ratio=round(rank_ratio, 4),
            is_psd=is_psd,
            recommended_engine="spectral_factor_lp_gpu",
            notes=(
                f"Low-rank dense quadratic (rank={rank} << N={N}, nullspace dim={N - rank}): "
                "ideal for Spectral-Factor-LP + GPU exact local search."
            ),
        )

    if is_psd:
        return StructureProfile(
            problem_class="low_rank_qp",
            n_vars=N,
            density=round(density, 5),
            numerical_rank=rank,
            rank_ratio=round(rank_ratio, 4),
            is_psd=True,
            recommended_engine="fast_coordinate_descent",
            gate_warning="dense_full_rank_psd",
            notes=(
                f"Honest negative-control gate triggered (Q06-E004B regime): dense full-rank PSD bowl "
                f"(rank={rank}/{N}, density={density:.2f}) lacks sparse domain walls or low-rank "
                "hedged nullspace; routing to fast O(N) coordinate descent."
            ),
        )

    return StructureProfile(
        problem_class="ising_qubo",
        n_vars=N,
        density=round(density, 5),
        numerical_rank=rank,
        rank_ratio=round(rank_ratio, 4),
        is_psd=False,
        avg_degree=round(avg_deg, 2),
        recommended_engine="corrtunnel_dsb",
        gate_warning="dense_indefinite_sk_like",
        notes=(
            f"Dense indefinite quadratic (SK-like, rank={rank}/{N}, density={density:.2f}): "
            "Q10-E001 routes to corrtunnel_dsb with AEG self-gate disabling spatial coarsening on SK."
        ),
    )
