"""Axyndra RG-Ising v0.2.0: Multi-Level Recursive Real-Space & Correlation-Core
Domain Renormalization (4L-RG-v2, AEG, & CorrTunnel-RG) for GPU Ising / QUBO Optimization."""

__version__ = "0.2.0"

from axyndra_opt.engines.ising_rg.graph import (
    SparseIsingGraph,
    exact_fp64_energy,
    gen_2d_torus,
    gen_3d_cubic,
    gen_chimera,
    gen_tile_planted_2d,
    gen_tile_planted_3d,
    load_gset_graph,
)
from axyndra_opt.engines.ising_rg.adaptive_pt import (
    katzgraber_update_betas,
    run_adaptive_pt_icm,
)
from axyndra_opt.engines.ising_rg.gpu_rg import (
    connected_signature_domains_gpu,
    contract_sparse_graph_gpu,
    exact_fp64_energy_gpu,
    macro_pt_solve_gpu,
    make_gpu_rg_solver,
    rg_mdr_solve_recursive_gpu,
    run_dsb_gpu_4lrg,
)
from axyndra_opt.engines.ising_rg.aeg import (
    AEGSelfGate,
    aeg_rg_solve_gpu,
    corr_cluster_domains_gpu,
    run_aeg_dsb_gpu,
    run_aeg_pt_icm_gpu,
)
from axyndra_opt.engines.ising_rg.corr_tunnel import (
    compute_local_satisfaction_gpu,
    corr_backbone_domains_gpu,
    corr_tunnel_rg_solve_gpu,
    frustration_gated_dilate_gpu,
    run_corr_tunnel_dsb_gpu,
    run_corr_tunnel_pt_icm_gpu,
)
from axyndra_opt.engines.ising_rg.rewiring import (
    make_2d_torus_edges,
    make_3d_cubic_edges,
    rewire_degree_preserving,
)
from axyndra_opt.engines.ising_rg.solvers import (
    run_dsb_arm,
    run_pt_icm,
    run_pt_icm_4lrg,
)

__all__ = [
    "__version__",
    "SparseIsingGraph",
    "exact_fp64_energy",
    "exact_fp64_energy_gpu",
    "gen_2d_torus",
    "gen_3d_cubic",
    "gen_chimera",
    "gen_tile_planted_2d",
    "gen_tile_planted_3d",
    "load_gset_graph",
    "katzgraber_update_betas",
    "run_adaptive_pt_icm",
    "connected_signature_domains_gpu",
    "contract_sparse_graph_gpu",
    "macro_pt_solve_gpu",
    "rg_mdr_solve_recursive_gpu",
    "make_gpu_rg_solver",
    "run_dsb_gpu_4lrg",
    "AEGSelfGate",
    "corr_cluster_domains_gpu",
    "aeg_rg_solve_gpu",
    "run_aeg_dsb_gpu",
    "run_aeg_pt_icm_gpu",
    "compute_local_satisfaction_gpu",
    "corr_backbone_domains_gpu",
    "frustration_gated_dilate_gpu",
    "corr_tunnel_rg_solve_gpu",
    "run_corr_tunnel_dsb_gpu",
    "run_corr_tunnel_pt_icm_gpu",
    "make_2d_torus_edges",
    "make_3d_cubic_edges",
    "rewire_degree_preserving",
    "run_dsb_arm",
    "run_pt_icm",
    "run_pt_icm_4lrg",
]
