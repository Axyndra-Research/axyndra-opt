"""Independent, zero-shared-code exact verifiers for all four `axyndra-opt` problem classes.

Every solver entrypoint in `axyndra_opt.api` runs the corresponding verifier on its final
candidate and attaches a `VerificationReport` to `SolveResult`.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from .types import VerificationReport


def verify_ising_solution(
    edges: list[tuple[int, int, float]],
    n_vars: int,
    spins: np.ndarray,
    claimed_energy: float,
    h: np.ndarray | None = None,
    *,
    tol: float = 1e-6,
) -> VerificationReport:
    """Verify spin vector `s in {-1, +1}^N` and exact Ising objective `sum_{(u,v,w)} w*s_u*s_v + sum h_i*s_i`."""
    s = np.asarray(spins, dtype=np.float64)
    violations: list[str] = []
    if s.shape != (n_vars,):
        violations.append(f"Shape mismatch: expected ({n_vars},), got {s.shape}")
        return VerificationReport(False, float("nan"), claimed_energy, False, violations)
    if not np.all((s == 1.0) | (s == -1.0)):
        violations.append("Spins contain values outside {-1, +1}")

    e_quad = 0.0
    for u, v, w in edges:
        e_quad += float(w) * float(s[u]) * float(s[v])
    e_lin = float(np.dot(h, s)) if h is not None else 0.0
    verified = float(e_quad + e_lin)
    exact_match = abs(verified - float(claimed_energy)) <= tol * max(1.0, abs(verified))
    if not exact_match:
        violations.append(f"Claimed energy {claimed_energy} != verified {verified}")

    return VerificationReport(
        valid=(len(violations) == 0),
        verified_objective=verified,
        claimed_objective=float(claimed_energy),
        exact_match=exact_match,
        violations=violations,
        breakdown={"quadratic": e_quad, "linear": e_lin},
    )


def verify_qubo_solution(
    Q: np.ndarray,
    c: np.ndarray | None,
    x: np.ndarray,
    claimed_objective: float,
    *,
    tol: float = 1e-6,
) -> VerificationReport:
    """Verify binary `x in {0, 1}^N` and exact QUBO objective `x^T Q x + c^T x`."""
    Q = np.asarray(Q, dtype=np.float64)
    xv = np.asarray(x, dtype=np.float64)
    N = Q.shape[0]
    violations: list[str] = []
    if xv.shape != (N,):
        violations.append(f"Shape mismatch: expected ({N},), got {xv.shape}")
        return VerificationReport(False, float("nan"), claimed_objective, False, violations)
    if not np.all((xv == 0.0) | (xv == 1.0)):
        violations.append("QUBO vector contains values outside {0, 1}")

    e_quad = float(xv @ (Q @ xv))
    e_lin = float(np.dot(c, xv)) if c is not None else 0.0
    verified = e_quad + e_lin
    exact_match = abs(verified - float(claimed_objective)) <= tol * max(1.0, abs(verified))
    if not exact_match:
        violations.append(f"Claimed objective {claimed_objective} != verified {verified}")
    return VerificationReport(
        valid=(len(violations) == 0),
        verified_objective=verified,
        claimed_objective=float(claimed_objective),
        exact_match=exact_match,
        violations=violations,
        breakdown={"quadratic": e_quad, "linear": e_lin},
    )


def verify_low_rank_qp_solution(
    Q: np.ndarray,
    c: np.ndarray,
    x: np.ndarray,
    claimed_objective: float,
    *,
    lb: np.ndarray,
    ub: np.ndarray,
    weights: np.ndarray | None = None,
    budget: float | None = None,
    min_sum: float | None = None,
    max_sum: float | None = None,
    tol: float = 1e-6,
) -> VerificationReport:
    """Verify constrained integer QP `0.5 * x^T Q x + c^T x` with exact integer/box/budget checks."""
    Q = np.asarray(Q, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    xv = np.asarray(x, dtype=np.int64)
    lb_i = np.asarray(lb, dtype=np.int64)
    ub_i = np.asarray(ub, dtype=np.int64)
    N = Q.shape[0]
    violations: list[str] = []

    if xv.shape != (N,):
        violations.append(f"Shape mismatch: expected ({N},), got {xv.shape}")
        return VerificationReport(False, float("nan"), claimed_objective, False, violations)
    if np.any(xv < lb_i) or np.any(xv > ub_i):
        violations.append("Box bound violation (x < lb or x > ub)")

    l1_usage = float(np.dot(np.abs(xv), weights)) if weights is not None else float(np.sum(np.abs(xv)))
    if budget is not None and l1_usage > float(budget) + 1e-9:
        violations.append(f"Budget exceeded: {l1_usage} > {budget}")

    s_val = float(np.sum(xv))
    if min_sum is not None and s_val < float(min_sum) - 1e-9:
        violations.append(f"Sum below min_sum: {s_val} < {min_sum}")
    if max_sum is not None and s_val > float(max_sum) + 1e-9:
        violations.append(f"Sum above max_sum: {s_val} > {max_sum}")

    xf = xv.astype(np.float64)
    e_quad = 0.5 * float(xf @ (Q @ xf))
    e_lin = float(np.dot(c, xf))
    verified = e_quad + e_lin
    exact_match = abs(verified - float(claimed_objective)) <= tol * max(1.0, abs(verified))
    if not exact_match:
        violations.append(f"Claimed objective {claimed_objective} != verified {verified}")

    return VerificationReport(
        valid=(len(violations) == 0),
        verified_objective=verified,
        claimed_objective=float(claimed_objective),
        exact_match=exact_match,
        violations=violations,
        breakdown={"quadratic": e_quad, "linear": e_lin, "budget_used": l1_usage, "sum": s_val},
    )


def verify_network_qap_solution(
    n_nodes: int,
    arcs: list[tuple[int, int]],
    demands: np.ndarray,
    d_min: int,
    d_max: int,
    claimed_objective: int,
    flows: dict[tuple[int, int, int], int] | None = None,
    demand_scale: int = 1000,
) -> VerificationReport:
    """Verify directed degree-constrained multicommodity min-congestion network (`08-network` exact mirror).

    When `flows` (`(source, u, v) -> integer_flow`) is supplied, independently checks:
      - degree bounds `[d_min, d_max]`, no self-loops/duplicates, strong connectivity,
      - exact flow conservation at every `(source, node)` matching `demand_scale * demands[s, t]`,
      - exact max-edge congestion `max_e sum_s f[s, e] == claimed_objective`.
    """
    violations: list[str] = []
    out_deg = [0] * n_nodes
    in_deg = [0] * n_nodes
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    rev_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    seen: set[tuple[int, int]] = set()

    for u, v in arcs:
        if not (0 <= u < n_nodes and 0 <= v < n_nodes):
            violations.append(f"Arc ({u}, {v}) out of range 0..{n_nodes - 1}")
            continue
        if u == v:
            violations.append(f"Self-loop ({u}, {v})")
            continue
        if (u, v) in seen:
            violations.append(f"Duplicate arc ({u}, {v})")
            continue
        seen.add((u, v))
        adj[u].append(v)
        rev_adj[v].append(u)
        out_deg[u] += 1
        in_deg[v] += 1

    for i in range(n_nodes):
        if out_deg[i] < d_min or out_deg[i] > d_max:
            violations.append(f"Node {i} out-degree {out_deg[i]} outside [{d_min}, {d_max}]")
        if in_deg[i] < d_min or in_deg[i] > d_max:
            violations.append(f"Node {i} in-degree {in_deg[i]} outside [{d_min}, {d_max}]")

    # Strong connectivity check (forward + reverse BFS from node 0)
    for tag, g in (("forward", adj), ("reverse", rev_adj)):
        vis = {0}
        q = deque([0])
        while q:
            u = q.popleft()
            for w in g[u]:
                if w not in vis:
                    vis.add(w)
                    q.append(w)
        if len(vis) != n_nodes:
            violations.append(f"Digraph not strongly connected ({tag} BFS reached {len(vis)}/{n_nodes})")

    dem = np.asarray(demands, dtype=np.int64)
    if flows is not None:
        edge_load: dict[tuple[int, int], int] = {e: 0 for e in seen}
        bal: dict[tuple[int, int], int] = {}
        for (s, u, v), val in flows.items():
            iv = int(val)
            if iv < 0:
                violations.append(f"Negative flow {iv} on ({s}, {u}, {v})")
            if (u, v) not in seen:
                violations.append(f"Flow on non-existent arc ({u}, {v})")
                continue
            edge_load[(u, v)] += iv
            bal[(s, u)] = bal.get((s, u), 0) + iv
            bal[(s, v)] = bal.get((s, v), 0) - iv

        for s in range(n_nodes):
            tot_out_s = int(sum(int(dem[s, t]) for t in range(n_nodes) if t != s)) * demand_scale
            for v in range(n_nodes):
                exp = tot_out_s if v == s else (-int(dem[s, v]) * demand_scale)
                got = bal.get((s, v), 0)
                if got != exp:
                    violations.append(f"Flow conservation mismatch at (s={s}, v={v}): got {got} != {exp}")
                    break

        verified = max(edge_load.values()) if edge_load else 0
        exact_match = (verified == int(claimed_objective))
        if not exact_match:
            violations.append(f"Claimed max congestion {claimed_objective} != verified {verified}")
        return VerificationReport(
            valid=(len(violations) == 0),
            verified_objective=verified,
            claimed_objective=int(claimed_objective),
            exact_match=exact_match,
            violations=violations[:10],
            breakdown={"n_arcs": len(seen), "max_edge_load": verified, "mode": "integral_flow"},
        )

    # Fallback: exact shortest-path hop-weighted cost when flows are not provided
    total_cost = 0
    for s in range(n_nodes):
        dist = [-1] * n_nodes
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if dist[w] == -1:
                    dist[w] = dist[u] + 1
                    q.append(w)
        for t in range(n_nodes):
            if s != t and int(dem[s, t]) > 0 and dist[t] >= 0:
                total_cost += int(dem[s, t]) * dist[t]

    exact_match = (total_cost == int(claimed_objective))
    return VerificationReport(
        valid=(len(violations) == 0 and exact_match),
        verified_objective=total_cost,
        claimed_objective=int(claimed_objective),
        exact_match=exact_match,
        violations=violations,
        breakdown={"n_arcs": len(seen), "mode": "shortest_path"},
    )


def verify_steiner_packing_solution(
    edges: list[tuple[int, int, int]],
    nets: dict[int, list[int]],
    sol_edges: dict[int, list[tuple[int, int]]],
    claimed_cost: int,
) -> VerificationReport:
    """Verify node-disjoint Steiner tree packing (exact mirror of QOBLIB `04-steiner/check`)."""
    violations: list[str] = []
    arc_map: dict[tuple[int, int], int] = {}
    for u, v, w in edges:
        k = (u, v) if u < v else (v, u)
        arc_map[k] = int(w)

    used_by: dict[int, int] = {}
    total_cost = 0
    per_net_cost: dict[int, int] = {}

    for net_id, terms in sorted(nets.items()):
        tset = set(terms)
        es = sol_edges.get(net_id, [])
        if not es:
            violations.append(f"Net {net_id} has no edges")
            continue
        adj: dict[int, list[int]] = {}
        nodes: set[int] = set()
        seen_e: set[tuple[int, int]] = set()
        nc = 0
        for u, v in es:
            key = (u, v) if u < v else (v, u)
            if key not in arc_map:
                violations.append(f"Net {net_id} uses invalid edge ({u}, {v})")
                continue
            if key in seen_e:
                violations.append(f"Net {net_id} has duplicate edge ({u}, {v})")
                continue
            seen_e.add(key)
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
            nodes.add(u)
            nodes.add(v)
            nc += arc_map[key]

        for t in tset:
            if t not in nodes:
                violations.append(f"Net {net_id} missing terminal {t}")
        if tset and tset.issubset(nodes):
            start = next(iter(tset))
            vis = {start}
            q = deque([start])
            while q:
                cur = q.popleft()
                for nb in adj.get(cur, ()):
                    if nb not in vis:
                        vis.add(nb)
                        q.append(nb)
            for t in tset:
                if t not in vis:
                    violations.append(f"Net {net_id} terminal {t} disconnected")

        for u in nodes:
            if u in used_by:
                violations.append(f"Node {u} shared by nets {used_by[u]} and {net_id}")
            else:
                used_by[u] = net_id

        per_net_cost[net_id] = nc
        total_cost += nc

    exact_match = (total_cost == int(claimed_cost))
    if not exact_match:
        violations.append(f"Claimed cost {claimed_cost} != verified {total_cost}")

    return VerificationReport(
        valid=(len(violations) == 0),
        verified_objective=total_cost,
        claimed_objective=int(claimed_cost),
        exact_match=exact_match,
        violations=violations,
        breakdown={"n_nets": len(nets), "n_nodes_used": len(used_by), "per_net_cost": per_net_cost},
    )
