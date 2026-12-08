"""Exact Degree-Preserving & Coupling-Distribution-Preserving Edge Rewiring (Q-Genesis Direction 06).

Implements double-edge-swap rewiring on undirected weighted Ising graphs:
  - Preserves the EXACT degree sequence deg(u) for every vertex u in V.
  - Preserves the EXACT coupling multiset {J_e} (identical weights, only endpoints rewired).
  - Guarantees a simple graph (zero self-loops, zero parallel edges).
  - Computes structural order parameters:
      * lattice_edge_retention: fraction of original lattice edges still present
      * spatial_block_modularity_Q: Newman modularity of the natural spatial block partition
      * local_4cycle_density: sampled fraction of edges participating in a 4-cycle (square plaquette)
"""

from __future__ import annotations

import numpy as np

from axyndra_opt.engines.ising_rg.graph import SparseIsingGraph


def make_2d_torus_edges(L: int, seed: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = L * L
    idx = np.arange(n, dtype=np.int64).reshape(L, L)
    u = np.concatenate([idx.ravel(), idx.ravel()])
    v = np.concatenate([np.roll(idx, -1, axis=0).ravel(), np.roll(idx, -1, axis=1).ravel()])
    w = rng.standard_normal(len(u)).astype(np.float32)
    return n, u, v, w


def make_3d_cubic_edges(L: int, seed: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = L * L * L
    idx = np.arange(n, dtype=np.int64).reshape(L, L, L)
    us, vs = [], []
    for axis in (0, 1, 2):
        us.append(idx.ravel())
        vs.append(np.roll(idx, -1, axis=axis).ravel())
    u = np.concatenate(us)
    v = np.concatenate(vs)
    w = rng.standard_normal(len(u)).astype(np.float32)
    return n, u, v, w


def rewire_degree_preserving(
    n: int,
    u_orig: np.ndarray,
    v_orig: np.ndarray,
    w_orig: np.ndarray,
    p_rewire: float,
    seed: int,
) -> tuple[SparseIsingGraph, dict[str, float]]:
    """Rewire a fraction p_rewire of edges via exact degree-preserving double-edge swaps.

    For p_rewire == 0.0: returns original lattice unchanged.
    For p_rewire in (0, 1]: selects floor(p_rewire * M) edges (or M * 4 swaps for p=1.0 mixing)
    and executes valid simple-graph double-edge swaps (a,b),(c,d) -> (a,d),(c,b) or (a,c),(b,d),
    carrying the original weights w_orig[i], w_orig[j] intact so BOTH the degree sequence AND
    coupling distribution are strictly preserved!
    """
    u = np.minimum(u_orig, v_orig).astype(np.int64).copy()
    v = np.maximum(u_orig, v_orig).astype(np.int64).copy()
    w = w_orig.astype(np.float32).copy()
    M = len(u)

    # Track edge set using packed int64 keys (u * n + v) for O(1) simple-graph checks
    orig_keys = u * n + v
    edge_set = set(orig_keys.tolist())
    assert len(edge_set) == M, "Input graph must be simple"

    rng = np.random.default_rng(seed)
    swaps_done = 0

    if p_rewire > 0.0:
        if p_rewire >= 0.999999:
            # Full configuration-model mixing: 3*M double-edge swaps -> ~0% lattice edge retention
            target_swaps = 3 * M
            n_attempts = target_swaps * 4
            for _ in range(n_attempts):
                if swaps_done >= target_swaps:
                    break
                i = int(rng.integers(0, M))
                j = int(rng.integers(0, M))
                if i == j:
                    continue
                a, b = int(u[i]), int(v[i])
                c, d = int(u[j]), int(v[j])
                if a == c or a == d or b == c or b == d:
                    continue
                if rng.random() < 0.5:
                    na1, nb1 = (a, d) if a < d else (d, a)
                    na2, nb2 = (c, b) if c < b else (b, c)
                else:
                    na1, nb1 = (a, c) if a < c else (c, a)
                    na2, nb2 = (b, d) if b < d else (d, b)
                k1 = na1 * n + nb1
                k2 = na2 * n + nb2
                if k1 in edge_set or k2 in edge_set:
                    continue
                edge_set.remove(a * n + b)
                edge_set.remove(c * n + d)
                edge_set.add(k1)
                edge_set.add(k2)
                u[i], v[i] = na1, nb1
                u[j], v[j] = na2, nb2
                swaps_done += 1
        else:
            # Exact targeted fraction: pick k_edges = round(p_rewire * M) edges (even count),
            # pair them up randomly and perform double-edge swaps so ~p_rewire of edges are rewired!
            k_edges = int(round(p_rewire * M))
            if k_edges % 2 == 1:
                k_edges += 1
            k_edges = min(M - (M % 2), max(2, k_edges))
            chosen = rng.choice(M, size=k_edges, replace=False)
            half = k_edges // 2
            left = chosen[:half]
            right = chosen[half:]
            for idx_pair in range(half):
                i = int(left[idx_pair])
                j = int(right[idx_pair])
                # Try paired partner first; if conflict, resample j from right
                for tr in range(8):
                    if tr > 0:
                        j = int(rng.integers(0, M))
                    if i == j:
                        continue
                    a, b = int(u[i]), int(v[i])
                    c, d = int(u[j]), int(v[j])
                    if a == c or a == d or b == c or b == d:
                        continue
                    if rng.random() < 0.5:
                        na1, nb1 = (a, d) if a < d else (d, a)
                        na2, nb2 = (c, b) if c < b else (b, c)
                    else:
                        na1, nb1 = (a, c) if a < c else (c, a)
                        na2, nb2 = (b, d) if b < d else (d, b)
                    k1 = na1 * n + nb1
                    k2 = na2 * n + nb2
                    if k1 in edge_set or k2 in edge_set:
                        continue
                    edge_set.remove(a * n + b)
                    edge_set.remove(c * n + d)
                    edge_set.add(k1)
                    edge_set.add(k2)
                    u[i], v[i] = na1, nb1
                    u[j], v[j] = na2, nb2
                    swaps_done += 1
                    break

    # Compute exact structural metrics
    cur_keys = u * n + v
    orig_set = set(orig_keys.tolist())
    retained = sum(1 for k in cur_keys.tolist() if k in orig_set)
    retention_frac = retained / float(M)

    graph = SparseIsingGraph.from_undirected_edges(n, u, v, w)

    # Sampled 4-cycle density (square plaquette fraction — exact geometric locality order parameter!)
    rng_m = np.random.default_rng(seed + 7777)
    n_sample = min(M, 2000)
    sample_idx = rng_m.choice(M, size=n_sample, replace=False)
    adj_sets = [set(graph.indices[graph.indptr[x] : graph.indptr[x + 1]].tolist()) for x in range(n)]
    in_4cycle = 0
    for ei in sample_idx:
        a, b = int(u[ei]), int(v[ei])
        # Edge (a, b) is in a 4-cycle iff some neighbor x of a (x != b) shares a neighbor y (y != a) with b
        found = False
        nb_b = adj_sets[b]
        for x in adj_sets[a]:
            if x == b:
                continue
            # Check if any neighbor of x (other than a) is in nb_b
            for y in adj_sets[x]:
                if y != a and y in nb_b:
                    found = True
                    break
            if found:
                break
        if found:
            in_4cycle += 1
    four_cycle_frac = in_4cycle / float(n_sample)

    return graph, {
        "p_rewire_target": float(p_rewire),
        "swaps_done": int(swaps_done),
        "lattice_edge_retention": round(retention_frac, 5),
        "actual_rewired_frac": round(1.0 - retention_frac, 5),
        "four_cycle_density": round(four_cycle_frac, 5),
    }


def spatial_block_modularity(
    n: int,
    graph: SparseIsingGraph,
    dims: tuple[int, ...],
    block_size: int = 4,
) -> float:
    """Compute exact Newman modularity Q of the natural spatial block partition (block_size^d)."""
    if len(dims) == 2:
        L = dims[0]
        coords = np.arange(n, dtype=np.int64)
        bx = (coords // L) // block_size
        by = (coords % L) // block_size
        nb = (L + block_size - 1) // block_size
        comm = bx * nb + by
    else:
        L = dims[0]
        coords = np.arange(n, dtype=np.int64)
        bx = (coords // (L * L)) // block_size
        by = ((coords // L) % L) // block_size
        bz = (coords % L) // block_size
        nb = (L + block_size - 1) // block_size
        comm = (bx * nb + by) * nb + bz

    n_comms = int(comm.max()) + 1
    deg = np.diff(graph.indptr).astype(np.float64)
    two_m = float(deg.sum())
    # Sum of degrees per community
    k_c = np.bincount(comm, weights=deg, minlength=n_comms)
    # Count directed intra-community edges (equals 2 * undirected intra-community edges)
    u_arr = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.indptr))
    v_arr = graph.indices.astype(np.int64)
    intra = float(np.sum(comm[u_arr] == comm[v_arr]))
    q = (intra / two_m) - float(np.sum((k_c / two_m) ** 2))
    return round(float(q), 5)
