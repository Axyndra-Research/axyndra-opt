"""Compact O(n + |E|) sparse Ising graph representation, FP64 verifier,
Stanford G-set loader, and deterministic benchmark instance generators."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import urllib.request

import numpy as np
import torch


@dataclass
class SparseIsingGraph:
    n: int
    edges_u: np.ndarray       # (E,) int64, u < v
    edges_v: np.ndarray       # (E,) int64, u < v
    edges_w: np.ndarray       # (E,) float32
    h_np: np.ndarray          # (n,) float32
    indptr: np.ndarray        # (n+1,) int64 symmetric CSR offsets
    indices: np.ndarray       # (2E,) int64 symmetric CSR neighbors
    weights: np.ndarray       # (2E,) float32 symmetric CSR weights
    nbr_idx_np: np.ndarray    # (n, max_deg) int64 padded neighbors
    nbr_w_np: np.ndarray      # (n, max_deg) float32 padded weights (0.0 for pad)
    max_deg: int
    frobenius_norm: float

    device: torch.device | None = None
    J_csr: torch.Tensor | None = None
    nbr_idx_gpu: torch.Tensor | None = None
    nbr_w_gpu: torch.Tensor | None = None
    h_gpu: torch.Tensor | None = None

    @classmethod
    def from_undirected_edges(
        cls,
        n: int,
        u: np.ndarray,
        v: np.ndarray,
        w: np.ndarray,
        h: np.ndarray | None = None,
    ) -> "SparseIsingGraph":
        u = np.asarray(u, dtype=np.int64)
        v = np.asarray(v, dtype=np.int64)
        w = np.asarray(w, dtype=np.float32)
        h_np = np.zeros(n, dtype=np.float32) if h is None else np.asarray(h, dtype=np.float32)

        swap = u > v
        uu = np.where(swap, v, u)
        vv = np.where(swap, u, v)
        keep = (uu != vv) & (w != 0.0)
        uu, vv, ww = uu[keep], vv[keep], w[keep]

        src = np.concatenate([uu, vv])
        dst = np.concatenate([vv, uu])
        wt = np.concatenate([ww, ww])

        if len(src) > 0:
            keys = src * np.int64(n) + dst
            order = np.argsort(keys, kind="mergesort")
            src, dst, wt = src[order], dst[order], wt[order]
            keys = keys[order]
            uniq_mask = np.empty(len(keys), dtype=np.bool_)
            uniq_mask[0] = True
            uniq_mask[1:] = keys[1:] != keys[:-1]
            if not np.all(uniq_mask):
                uniq_idx = np.flatnonzero(uniq_mask)
                src, dst = src[uniq_idx], dst[uniq_idx]
                wt = np.add.reduceat(wt, uniq_idx).astype(np.float32)
                nz = wt != 0.0
                src, dst, wt = src[nz], dst[nz], wt[nz]
            undir = src < dst
            uu, vv, ww = src[undir], dst[undir], wt[undir]

        deg = np.bincount(src, minlength=n).astype(np.int64)
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(deg, out=indptr[1:])
        max_deg = int(deg.max()) if n > 0 else 0
        max_deg_pad = max(1, max_deg)

        if len(src) > 0 and max_deg <= 256:
            nbr_idx_np = np.zeros((n, max_deg_pad), dtype=np.int64)
            nbr_w_np = np.zeros((n, max_deg_pad), dtype=np.float32)
            row_starts = np.repeat(indptr[:-1], deg)
            slots = np.arange(len(src), dtype=np.int64) - row_starts
            nbr_idx_np[src, slots] = dst
            nbr_w_np[src, slots] = wt
        else:
            nbr_idx_np = np.zeros((n, 1), dtype=np.int64)
            nbr_w_np = np.zeros((n, 1), dtype=np.float32)

        frob = float(math.sqrt(2.0 * float(np.sum(ww.astype(np.float64) ** 2)))) if len(ww) > 0 else 0.0
        return cls(
            n=n,
            edges_u=uu,
            edges_v=vv,
            edges_w=ww,
            h_np=h_np,
            indptr=indptr,
            indices=dst,
            weights=wt,
            nbr_idx_np=nbr_idx_np,
            nbr_w_np=nbr_w_np,
            max_deg=max_deg,
            frobenius_norm=frob,
        )

    def to_device(self, device: torch.device) -> "SparseIsingGraph":
        if self.device == device and self.J_csr is not None:
            return self
        crow = torch.tensor(self.indptr, device=device, dtype=torch.int32)
        col = torch.tensor(self.indices, device=device, dtype=torch.int32)
        val = torch.tensor(self.weights, device=device, dtype=torch.float32)
        self.J_csr = torch.sparse_csr_tensor(crow, col, val, size=(self.n, self.n), device=device)
        if self.max_deg <= 256:
            self.nbr_idx_gpu = torch.tensor(self.nbr_idx_np, device=device, dtype=torch.long)
            self.nbr_w_gpu = torch.tensor(self.nbr_w_np, device=device, dtype=torch.float32)
        else:
            self.nbr_idx_gpu = None
            self.nbr_w_gpu = None
        self.h_gpu = torch.tensor(self.h_np, device=device, dtype=torch.float32)
        self.device = device
        return self


def exact_fp64_energy(s_np: np.ndarray, g: SparseIsingGraph) -> float:
    """Exact O(|E|) FP64 Hamiltonian H(s) = sum_{(u,v,w)} w s_u s_v + h^T s."""
    s64 = s_np.astype(np.float64)
    quad = float(np.sum(g.edges_w.astype(np.float64) * s64[g.edges_u] * s64[g.edges_v])) if len(g.edges_w) > 0 else 0.0
    lin = float(np.dot(g.h_np.astype(np.float64), s64))
    return quad + lin


# ---------------------------------------------------------------------------
# Deterministic Benchmark Generators
# ---------------------------------------------------------------------------

def gen_2d_torus(L: int, seed: int) -> SparseIsingGraph:
    rng = np.random.default_rng(seed)
    n = L * L
    r, c = np.meshgrid(np.arange(L, dtype=np.int64), np.arange(L, dtype=np.int64), indexing="ij")
    u = (r * L + c).reshape(-1)
    eu = np.concatenate([u, u])
    ev = np.concatenate([(r * L + (c + 1) % L).reshape(-1), (((r + 1) % L) * L + c).reshape(-1)])
    ew = rng.normal(size=2 * n).astype(np.float32)
    return SparseIsingGraph.from_undirected_edges(n, eu, ev, ew)


def gen_3d_cubic(L: int, seed: int) -> SparseIsingGraph:
    rng = np.random.default_rng(seed)
    n = L * L * L
    x = np.arange(L, dtype=np.int64)
    xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
    u = ((xx * L + yy) * L + zz).reshape(-1)
    eu = np.concatenate([u, u, u])
    ev = np.concatenate([
        ((((xx + 1) % L) * L + yy) * L + zz).reshape(-1),
        ((xx * L + ((yy + 1) % L)) * L + zz).reshape(-1),
        ((xx * L + yy) * L + ((zz + 1) % L)).reshape(-1),
    ])
    ew = rng.normal(size=3 * n).astype(np.float32)
    return SparseIsingGraph.from_undirected_edges(n, eu, ev, ew)


def gen_chimera(M: int, N: int, seed: int) -> SparseIsingGraph:
    rng = np.random.default_rng(seed)
    n = 8 * M * N
    us, vs = [], []
    idx = lambda r, c, k: (r * N + c) * 8 + k
    for r in range(M):
        for c in range(N):
            for i in range(4):
                for j in range(4, 8):
                    us.append(idx(r, c, i)); vs.append(idx(r, c, j))
            if r + 1 < M:
                for i in range(4):
                    us.append(idx(r, c, i)); vs.append(idx(r + 1, c, i))
            if c + 1 < N:
                for j in range(4, 8):
                    us.append(idx(r, c, j)); vs.append(idx(r, c + 1, j))
    eu, ev = np.array(us, dtype=np.int64), np.array(vs, dtype=np.int64)
    return SparseIsingGraph.from_undirected_edges(n, eu, ev, rng.normal(size=len(eu)).astype(np.float32))


def gen_tile_planted_2d(L: int, seed: int, p_c2: float = 0.65) -> tuple[SparseIsingGraph, float, np.ndarray]:
    """Perera-Hamze-Katzgraber (PRE 2020) frustrated 2D torus with certified exact optimum E_opt."""
    assert L % 2 == 0
    rng = np.random.default_rng(seed)
    n = L * L
    s_star = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n)
    us, vs, ws = [], [], []
    e_opt = 0.0
    for r in range(L):
        for c in range(L):
            if (r + c) % 2 != 0:
                continue
            r1, c1 = (r + 1) % L, (c + 1) % L
            a, b, d, e = r * L + c, r * L + c1, r1 * L + c1, r1 * L + c
            if rng.random() < p_c2:
                bw = np.array([2.0, 2.0, 1.0, -1.0], dtype=np.float32)
                e_opt += 4.0
            else:
                bw = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float32)
                e_opt += 2.0
            rng.shuffle(bw)
            for (ui, vi), wv in zip([(a, b), (b, d), (d, e), (e, a)], bw):
                us.append(ui); vs.append(vi); ws.append(float(wv * s_star[ui] * s_star[vi]))
    g = SparseIsingGraph.from_undirected_edges(
        n, np.array(us, dtype=np.int64), np.array(vs, dtype=np.int64), np.array(ws, dtype=np.float32)
    )
    assert len(g.edges_u) == 2 * n and abs(exact_fp64_energy(s_star, g) - e_opt) < 1e-9
    return g, e_opt, s_star


_CUBE_EDGES = [
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
]
_CUBE_STATES = 2.0 * (((np.arange(256, dtype=np.int32)[:, None] >> np.arange(8, dtype=np.int32)[None, :]) & 1).astype(np.float64)) - 1.0
_CUBE_EDGE_PRODS = np.stack([_CUBE_STATES[:, u] * _CUBE_STATES[:, v] for u, v in _CUBE_EDGES], axis=1)


def gen_tile_planted_3d(L: int, seed: int) -> tuple[SparseIsingGraph, float, np.ndarray]:
    """Non-planar NP-hard 3D torus partitioned into edge-disjoint frustrated 2x2x2 cubes (exact E_opt)."""
    assert L % 2 == 0
    rng = np.random.default_rng(seed)
    n = L * L * L
    s_star = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n)
    us, vs, ws = [], [], []
    e_opt = 0.0
    for x in range(L):
        px = x & 1
        for y in range(px, L, 2):
            for z in range(px, L, 2):
                verts = [
                    (((x + dx) % L) * L + ((y + dy) % L)) * L + ((z + dz) % L)
                    for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)
                ]
                while True:
                    w = np.ones(12, dtype=np.float64)
                    neg = [int(rng.integers(0, 4)), int(rng.integers(4, 8)), int(rng.integers(8, 12))]
                    w[neg] = -1.0
                    pos = [i for i in range(12) if i not in neg]
                    w[rng.choice(pos, size=3, replace=False)] = 2.0
                    emax = float(np.max(_CUBE_EDGE_PRODS @ w))
                    if abs(float(np.sum(w)) - emax) < 1e-9:
                        e_opt += emax
                        for (lu, lv), wval in zip(_CUBE_EDGES, w):
                            gu, gv = verts[lu], verts[lv]
                            us.append(gu); vs.append(gv); ws.append(float(wval * s_star[gu] * s_star[gv]))
                        break
    g = SparseIsingGraph.from_undirected_edges(
        n, np.array(us, dtype=np.int64), np.array(vs, dtype=np.int64), np.array(ws, dtype=np.float32)
    )
    assert len(g.edges_u) == 3 * n and abs(exact_fp64_energy(s_star, g) - e_opt) < 1e-8
    return g, e_opt, s_star


def load_gset_graph(gname: str, data_dir: Path | str = "data/gset") -> tuple[SparseIsingGraph, float]:
    """Load (or auto-download from Stanford) an official G-set Max-Cut graph into Ising J = -w."""
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{gname}.txt"
    if not path.exists() or path.stat().st_size < 100:
        url = f"https://web.stanford.edu/~yyye/yyye/Gset/{gname}"
        req = urllib.request.Request(url, headers={"User-Agent": "Axyndra-RG-Ising/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            path.write_bytes(resp.read())
    lines = path.read_text(encoding="utf-8").splitlines()
    n, m_decl = map(int, lines[0].split())
    us, vs, ws = [], [], []
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 3:
            continue
        us.append(int(parts[0]) - 1)
        vs.append(int(parts[1]) - 1)
        ws.append(float(parts[2]))
    eu = np.array(us, dtype=np.int64)
    ev = np.array(vs, dtype=np.int64)
    w_cut = np.array(ws, dtype=np.float32)
    assert len(eu) == m_decl
    sum_w = float(np.sum(w_cut.astype(np.float64)))
    return SparseIsingGraph.from_undirected_edges(n, eu, ev, -w_cut), sum_w
