"""Automatic structural detection and honest negative-control routing for `axyndra-opt`.

Classifies input quadratic matrices / graphs before launching GPU kernels:
  - Sparse spin-glass / combinatorial graph -> `4L-RG-v2` / `CorrTunnel` + `AEGSelfGate`
  - Dense low-rank quadratic (`rank << n`, e.g., covariance risk or RAG embedding Gram)
      -> `Spectral-Factor-LP + GPU Exact Polish`
  - Dense full-rank PSD bowl (e.g., neural quantization Hessian `H = 2/N X X^T`, Q06-E004B)
      -> Explicitly triggers the `dense_full_rank_psd` guard and routes to fast O(n)
         coordinate descent instead of wasting GPU multi-scale compute.
"""

from __future__ import annotations

import numpy as np

from .types import StructureProfile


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
            notes="Sparse interaction graph: eligible for GPU multi-scale RG + CorrTunnel + AEG self-gate.",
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
        recommended_engine="gpu_pt_aeg",
        gate_warning="dense_indefinite_sk_like",
        notes=(
            f"Dense indefinite quadratic (SK-like, rank={rank}/{N}, density={density:.2f}): "
            "AEG self-gate disables spatial coarsening and runs pure GPU Parallel Tempering."
        ),
    )
