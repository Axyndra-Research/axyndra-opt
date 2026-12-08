"""`axyndra-opt` (`v0.1.1`) — Structure-First GPU+Exact Hybrid Combinatorial Optimization.

MIT License. Zero C++ build toolchain required (runtime NVRTC CUDA JIT + HiGHS/CP-SAT + exact verification).
"""

from .api import (
    detect_structure,
    solve_ising,
    solve_low_rank_qp,
    solve_network_qap,
    solve_portfolio,
    solve_qubo,
    solve_steiner_packing,
)
from .types import SolveResult, StructureProfile, VerificationReport

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "SolveResult",
    "StructureProfile",
    "VerificationReport",
    "detect_structure",
    "solve_ising",
    "solve_qubo",
    "solve_low_rank_qp",
    "solve_portfolio",
    "solve_network_qap",
    "solve_steiner_packing",
]
