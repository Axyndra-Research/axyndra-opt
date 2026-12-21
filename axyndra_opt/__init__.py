"""`axyndra-opt` (`v0.4.0`) — Structure-First GPU+Exact Hybrid Combinatorial Optimization.

MIT License. Zero C++ build toolchain required (runtime NVRTC CUDA JIT + HiGHS/CP-SAT + exact verification
+ anisotropy-debiased proven-optimal RAG context-window packing + zero-dependency MCP server).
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
from .rag import RagPackResult, estimate_tokens, pack_rag_context
from .structure import recommend_sparse_ising_engine
from .types import SolveResult, StructureProfile, VerificationReport

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "RagPackResult",
    "SolveResult",
    "StructureProfile",
    "VerificationReport",
    "detect_structure",
    "recommend_sparse_ising_engine",
    "estimate_tokens",
    "pack_rag_context",
    "solve_ising",
    "solve_qubo",
    "solve_low_rank_qp",
    "solve_portfolio",
    "solve_network_qap",
    "solve_steiner_packing",
]
