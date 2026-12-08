"""Command-line interface for `axyndra-opt` (`v0.1.0`): `bench`, `info`, and `mcp`."""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch

from . import __version__
from .api import (
    solve_ising,
    solve_low_rank_qp,
    solve_network_qap,
    solve_steiner_packing,
)
from .mcp_server import main as mcp_main


def cmd_info() -> int:
    cuda_ok = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if cuda_ok else "CPU-only (no CUDA device)"
    print(f"axyndra-opt v{__version__}")
    print(f"  PyTorch : {torch.__version__} | CUDA available: {cuda_ok}")
    print(f"  Device  : {gpu}")
    print("  Engines : ising_rg (4L-RG-v2 + CorrTunnel + AEG), low_rank_qp (Spectral-Factor-LP + GPU),")
    print("            network_qap (Warp Primal-Dual PT + HiGHS MILP), steiner_packing (GPU DW + MILP)")
    return 0


def cmd_bench(json_out: bool = False) -> int:
    """One-command ~20-45s reproducible verification benchmark across all 4 engines + negative control."""
    t_all = time.perf_counter()
    rng = np.random.default_rng(2026)
    records = []

    print(f"=== axyndra-opt v{__version__} Reproducible GPU+Exact Verification Benchmark ===")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}\n")

    # 1. Sparse 2D Frustrated Spin Glass (64x64 = 4,096 spins) -> 4L-RG-v2 + AEG
    L = 64
    edges_2d = []
    for r in range(L):
        for c in range(L):
            u = r * L + c
            v1 = r * L + ((c + 1) % L)
            v2 = ((r + 1) % L) * L + c
            edges_2d.append((u, v1, float(rng.choice([-1.0, 1.0]))))
            edges_2d.append((u, v2, float(rng.choice([-1.0, 1.0]))))
    r_ising = solve_ising(L * L, edges_2d, budget_s=1.5, seed=101)
    assert r_ising.verification.valid
    records.append(("1. Sparse Ising 2D 64x64 (4,096 spins)", r_ising.to_summary_dict()))
    print(f"[1/5] Sparse Ising 64x64    | engine={r_ising.engine:24s} | obj={r_ising.objective:10.1f} | valid={r_ising.verification.valid} | {r_ising.wall_s:5.2f}s")

    # 2. Low-Rank Diversity-Constrained RAG/Context Packing (N=250 chunks, rank=16 embeddings, token budget)
    N_rag, r_rag = 250, 16
    E = rng.standard_normal((r_rag, N_rag))
    E /= np.linalg.norm(E, axis=0, keepdims=True) + 1e-9
    Q_rag = 0.8 * (E.T @ E)
    c_rag = -rng.uniform(0.5, 3.0, size=N_rag)
    tok_w = rng.integers(50, 250, size=N_rag).astype(np.float64)
    r_rag_res = solve_low_rank_qp(Q_rag, c_rag, lb=np.zeros(N_rag), ub=np.ones(N_rag), weights=tok_w, budget=4000.0, seed=102)
    assert r_rag_res.verification.valid
    records.append(("2. Low-Rank RAG Packing (N=250, rank=16)", r_rag_res.to_summary_dict()))
    print(f"[2/5] Low-Rank RAG (r=16)   | engine={r_rag_res.engine:24s} | obj={r_rag_res.objective:10.3f} | valid={r_rag_res.verification.valid} | {r_rag_res.wall_s:5.2f}s")

    # 3. Honest Negative-Control Gate: Dense Full-Rank PSD Bowl (N=128, Q06-E004B quantization regime)
    A_psd = rng.standard_normal((128, 128))
    Q_psd = (A_psd.T @ A_psd) / 128.0 + 0.25 * np.eye(128)
    c_psd = rng.normal(0.0, 2.0, size=128)
    r_psd = solve_low_rank_qp(Q_psd, c_psd, lb=np.zeros(128), ub=np.ones(128), seed=103)
    assert r_psd.verification.valid and r_psd.structure.gate_warning == "dense_full_rank_psd"
    records.append(("3. Dense Full-Rank PSD Guard (N=128)", r_psd.to_summary_dict()))
    print(f"[3/5] Dense PSD Guard       | engine={r_psd.engine:24s} | obj={r_psd.objective:10.3f} | gate={r_psd.structure.gate_warning} | {r_psd.wall_s:5.2f}s")

    # 4. Directed 2-in/2-out Network Design (N=12, exact integral flow certification)
    N_net = 12
    dem = rng.integers(10, 90, size=(N_net, N_net))
    np.fill_diagonal(dem, 0)
    r_net = solve_network_qap(dem, gpu_time_s=1.0, polish_time_s=0.8, seed=104)
    assert r_net.verification.valid
    records.append(("4. Directed Network QAP (N=12)", r_net.to_summary_dict()))
    print(f"[4/5] Network QAP (N=12)    | engine={r_net.engine:24s} | obj={r_net.objective:10d} | valid={r_net.verification.valid} | {r_net.wall_s:5.2f}s")

    # 5. 3D Grid Node-Disjoint Steiner Tree Packing (12x12x2 = 288 nodes, 5 nets, 4 terminals/net)
    sx, sy, sz = 12, 12, 2
    edges_st = []
    def nid(x, y, z): return z * (sx * sy) + y * sx + x + 1
    for z in range(sz):
        for y in range(sy):
            for x in range(sx):
                u = nid(x, y, z)
                if x + 1 < sx: edges_st.append((u, nid(x + 1, y, z), 1))
                if y + 1 < sy: edges_st.append((u, nid(x, y + 1, z), 1))
                if z + 1 < sz: edges_st.append((u, nid(x, y, z + 1), 1))
    bdr = [nid(x, 0, 0) for x in range(sx)] + [nid(x, sy - 1, 0) for x in range(sx)] + \
          [nid(0, y, 0) for y in range(1, sy - 1)] + [nid(sx - 1, y, 0) for y in range(1, sy - 1)]
    chosen = rng.choice(bdr, size=20, replace=False).tolist()
    nets_st = {k + 1: chosen[4 * k : 4 * (k + 1)] for k in range(5)}
    r_st = solve_steiner_packing(edges=edges_st, nets=nets_st, lns_time_budget_s=1.5, seed=105)
    assert r_st.verification.valid
    records.append(("5. 3D Steiner Packing (12x12x2, 5 nets)", r_st.to_summary_dict()))
    print(f"[5/5] 3D Steiner (288n, 5K) | engine={r_st.engine:24s} | obj={r_st.objective:10d} | opt={r_st.proven_optimal} | {r_st.wall_s:5.2f}s")

    tot_s = time.perf_counter() - t_all
    print(f"\nALL 5/5 BENCHMARKS PASSED INDEPENDENT EXACT VERIFICATION in {tot_s:.2f}s.")
    if json_out:
        print(json.dumps({"total_wall_s": round(tot_s, 3), "benchmarks": records}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="axyndra-opt", description="Axyndra Research GPU+Exact Hybrid Optimizer")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="Show version, CUDA device, and available engines")
    b_p = sub.add_parser("bench", help="Run reproducible GPU+Exact verification benchmark across all 4 engines")
    b_p.add_argument("--json", action="store_true", help="Print full JSON summary")
    sub.add_parser("mcp", help="Run the axyndra-opt-mcp local JSON-RPC 2.0 stdio server")
    args = parser.parse_args(argv)
    if args.cmd == "info":
        return cmd_info()
    if args.cmd == "bench":
        return cmd_bench(json_out=args.json)
    if args.cmd == "mcp":
        mcp_main()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
