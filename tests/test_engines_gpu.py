"""GPU+Exact end-to-end solver and zero-drift equivalence tests across all four `axyndra-opt` engines."""

from __future__ import annotations

import unittest
import numpy as np
import torch

from axyndra_opt import (
    solve_ising,
    solve_low_rank_qp,
    solve_network_qap,
    solve_qubo,
    solve_steiner_packing,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for GPU engine verification")
class TestAxyndraOptEnginesGpu(unittest.TestCase):
    def test_1_sparse_ising_and_qubo_verified(self) -> None:
        rng = np.random.default_rng(201)
        L = 24
        edges = []
        for r in range(L):
            for c in range(L):
                u = r * L + c
                edges.append((u, r * L + (c + 1) % L, float(rng.choice([-1.0, 1.0]))))
                edges.append((u, ((r + 1) % L) * L + c, float(rng.choice([-1.0, 1.0]))))
        res = solve_ising(L * L, edges, budget_s=0.4, seed=201)
        self.assertTrue(res.verification.valid)
        self.assertTrue(res.verification.exact_match)

        # Sparse QUBO route
        Q = np.zeros((48, 48))
        for i in range(48):
            Q[i, (i + 1) % 48] = Q[(i + 1) % 48, i] = 1.0
        c_vec = -np.ones(48)
        rq = solve_qubo(Q, c_vec, budget_s=0.4, seed=202)
        self.assertTrue(rq.verification.valid)
        self.assertLessEqual(rq.objective, -20.0)

    def test_2_low_rank_qp_rag_packing_and_exact_l0(self) -> None:
        rng = np.random.default_rng(203)
        N, r = 120, 10
        E = rng.standard_normal((r, N))
        E /= np.linalg.norm(E, axis=0, keepdims=True) + 1e-9
        Q = 0.6 * (E.T @ E)
        c = -rng.uniform(0.5, 2.5, size=N)
        w = rng.integers(40, 160, size=N).astype(np.float64)
        res = solve_low_rank_qp(Q, c, lb=np.zeros(N), ub=np.ones(N), weights=w, budget=1800.0, seed=203)
        self.assertEqual(res.engine, "spectral_factor_lp_gpu")
        self.assertEqual(res.structure.numerical_rank, r)
        self.assertTrue(res.verification.valid)
        self.assertTrue(res.verification.exact_match)

        # Zero quadratic -> exact HiGHS MILP proven optimal
        res0 = solve_low_rank_qp(np.zeros((30, 30)), -rng.uniform(1.0, 5.0, size=30), weights=np.ones(30), budget=10.0)
        self.assertEqual(res0.engine, "exact_milp")
        self.assertTrue(res0.proven_optimal)
        self.assertTrue(res0.verification.valid)

    def test_3_network_qap_gpu_and_integral_cert(self) -> None:
        rng = np.random.default_rng(204)
        N = 10
        dem = rng.integers(10, 60, size=(N, N))
        np.fill_diagonal(dem, 0)
        res = solve_network_qap(dem, gpu_time_s=0.6, polish_time_s=0.6, seed=204)
        self.assertTrue(res.verification.valid)
        self.assertTrue(res.verification.exact_match)
        self.assertEqual(res.verification.breakdown["mode"], "integral_flow")

    def test_4_steiner_packing_gpu_dw_and_exact_opt(self) -> None:
        # 1) 4x4x2 grid with 3 crossing nets -> proven globally optimal!
        sx, sy, sz = 4, 4, 2
        def nid4(x, y, z): return z * 16 + y * 4 + x + 1
        e4 = (
            [(nid4(x, y, z), nid4(x + 1, y, z), 1) for z in range(sz) for y in range(sy) for x in range(sx - 1)]
            + [(nid4(x, y, z), nid4(x, y + 1, z), 1) for z in range(sz) for y in range(sy - 1) for x in range(sx)]
            + [(nid4(x, y, z), nid4(x, y, z + 1), 1) for z in range(sz - 1) for y in range(sy) for x in range(sx)]
        )
        nets4 = {1: [nid4(0, 0, 0), nid4(3, 3, 0)], 2: [nid4(3, 0, 0), nid4(0, 3, 0)], 3: [nid4(1, 0, 0), nid4(2, 3, 0)]}
        res4 = solve_steiner_packing(edges=e4, nets=nets4, lns_time_budget_s=0.5, global_milp_limit_s=3.0, seed=205)
        self.assertTrue(res4.verification.valid)
        self.assertTrue(res4.proven_optimal)

        # 2) Larger 6x6x2 grid with 3 multi-terminal nets -> exact verification + tight lower bound
        sx, sy, sz = 6, 6, 2
        def nid(x, y, z): return z * (sx * sy) + y * sx + x + 1
        edges = (
            [(nid(x, y, z), nid(x + 1, y, z), 1) for z in range(sz) for y in range(sy) for x in range(sx - 1)]
            + [(nid(x, y, z), nid(x, y + 1, z), 1) for z in range(sz) for y in range(sy - 1) for x in range(sx)]
            + [(nid(x, y, z), nid(x, y, z + 1), 1) for z in range(sz - 1) for y in range(sy) for x in range(sx)]
        )
        nets = {
            1: [nid(0, 0, 0), nid(5, 5, 0), nid(0, 5, 0)],
            2: [nid(5, 0, 0), nid(2, 5, 0), nid(5, 2, 0)],
            3: [nid(1, 0, 0), nid(4, 5, 0)],
        }
        res = solve_steiner_packing(edges=edges, nets=nets, lns_time_budget_s=0.8, global_milp_limit_s=0.0, seed=205)
        self.assertTrue(res.verification.valid)
        self.assertTrue(res.verification.exact_match)
        self.assertLessEqual(res.opt_bound, res.objective)


if __name__ == "__main__":
    unittest.main()
