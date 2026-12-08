"""Typed data models for `axyndra-opt` (`v0.1.0`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class StructureProfile:
    """Measured structural properties used for automatic solver routing and negative-control gating."""

    problem_class: str           # "ising_qubo" | "low_rank_qp" | "network_qap" | "steiner_packing"
    n_vars: int
    density: float
    numerical_rank: int | None = None
    rank_ratio: float | None = None
    is_psd: bool | None = None
    avg_degree: float | None = None
    recommended_engine: str = ""
    gate_warning: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerificationReport:
    """Output of an independent zero-shared-code exact feasibility & objective verifier."""

    valid: bool
    verified_objective: float | int
    claimed_objective: float | int
    exact_match: bool
    violations: list[str] = field(default_factory=list)
    breakdown: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SolveResult:
    """Unified return type for every `axyndra-opt` solver."""

    problem_class: str
    engine: str
    objective: float | int
    solution: Any
    proven_optimal: bool
    opt_bound: float | int | None
    structure: StructureProfile
    verification: VerificationReport
    wall_s: float
    gpu_wall_s: float
    cpu_wall_s: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "problem_class": self.problem_class,
            "engine": self.engine,
            "objective": self.objective,
            "proven_optimal": self.proven_optimal,
            "opt_bound": self.opt_bound,
            "wall_s": round(self.wall_s, 4),
            "gpu_wall_s": round(self.gpu_wall_s, 4),
            "cpu_wall_s": round(self.cpu_wall_s, 4),
            "structure": self.structure.to_dict(),
            "verification": self.verification.to_dict(),
            "metadata": self.metadata,
        }
