"""Unit tests for automatic structure detection, honest negative-control guards, and independent verifiers."""

from __future__ import annotations

import unittest
import numpy as np

from axyndra_opt import detect_structure, recommend_sparse_ising_engine, solve_low_rank_qp
from axyndra_opt.verifiers import (
    verify_ising_solution,
    verify_low_rank_qp_solution,
    verify_network_qap_solution,
    verify_qubo_solution,
    verify_steiner_packing_solution,
)


class TestStructureAndVerifiers(unittest.TestCase):
    def test_structure_detection_four_regimes(self) -> None:
        rng = np.random.default_rng(7)
        # 1. Sparse graph -> gpu_rg_aeg
        Q_sp = np.zeros((64, 64))
        for i in range(64):
            Q_sp[i, (i + 1) % 64] = Q_sp[(i + 1) % 64, i] = 1.0
        p_sp = detect_structure(Q_sp)
        self.assertEqual(p_sp.recommended_engine, "gpu_rg_aeg")
        self.assertIsNone(p_sp.gate_warning)

        # 2. Low-rank dense PSD -> spectral_factor_lp_gpu
        F = rng.standard_normal((8, 120))
        Q_lr = F.T @ F
        p_lr = detect_structure(Q_lr)
        self.assertEqual(p_lr.recommended_engine, "spectral_factor_lp_gpu")
        self.assertEqual(p_lr.numerical_rank, 8)
        self.assertTrue(p_lr.is_psd)

        # 3. Dense full-rank PSD bowl (honest Q06-E004B negative-control gate!) -> fast_coordinate_descent
        A = rng.standard_normal((96, 96))
        Q_psd = A.T @ A / 96.0 + 0.5 * np.eye(96)
        p_psd = detect_structure(Q_psd)
        self.assertEqual(p_psd.recommended_engine, "fast_coordinate_descent")
        self.assertEqual(p_psd.gate_warning, "dense_full_rank_psd")

        # 5. Sparse Q10-E001 topology auto-router checks
        # 5a. 2D grid (16x16=256, avg_deg=4, localized) -> corrtunnel_pt
        e_2d = []
        for y in range(16):
            for x in range(16):
                i = y * 16 + x
                e_2d.append((i, y * 16 + ((x + 1) % 16), 1.0))
                e_2d.append((i, ((y + 1) % 16) * 16 + x, -1.0))
        eng_2d, feats_2d, _ = recommend_sparse_ising_engine(256, e_2d)
        self.assertEqual(eng_2d, "corrtunnel_pt")
        self.assertAlmostEqual(feats_2d["avg_degree"], 4.0, places=2)

        # 5b. Dense random graph -> corrtunnel_dsb
        e_dense = [(i, j, float(rng.normal())) for i in range(60) for j in range(i + 1, 60) if rng.random() < 0.5]
        eng_d, _, _ = recommend_sparse_ising_engine(60, e_dense)
        self.assertEqual(eng_d, "corrtunnel_dsb")

        # 5c. Hub-heavy star/scale-free graph -> corrtunnel_pt
        e_hub = [(0, j, 1.0) for j in range(1, 200)] + [(j, j + 1, -1.0) for j in range(1, 199)]
        eng_h, feats_h, _ = recommend_sparse_ising_engine(200, e_hub)
        self.assertEqual(eng_h, "corrtunnel_pt")
        self.assertGreater(feats_h["hub_ratio"], 3.5)

        # 5d. Random non-local 4-regular expander -> pure_adapt_pt
        stubs = np.repeat(np.arange(400), 4)
        rng.shuffle(stubs)
        e_exp = [(int(stubs[i]), int(stubs[i + 1]), 1.0) for i in range(0, len(stubs), 2) if stubs[i] != stubs[i + 1]]
        eng_e, _, _ = recommend_sparse_ising_engine(400, e_exp)
        self.assertEqual(eng_e, "pure_adapt_pt")

        # 6. Zero quadratic -> exact_milp
        p_lin = detect_structure(np.zeros((32, 32)))
        self.assertEqual(p_lin.recommended_engine, "exact_milp")
        self.assertEqual(p_lin.numerical_rank, 0)

    def test_dense_psd_negative_control_routes_to_fast_cd(self) -> None:
        rng = np.random.default_rng(11)
        A = rng.standard_normal((64, 64))
        Q = A.T @ A / 64.0 + 0.3 * np.eye(64)
        c = rng.normal(0.0, 2.0, size=64)
        res = solve_low_rank_qp(Q, c, lb=np.zeros(64), ub=np.ones(64), device="cpu")
        self.assertEqual(res.engine, "fast_coordinate_descent")
        self.assertEqual(res.structure.gate_warning, "dense_full_rank_psd")
        self.assertTrue(res.verification.valid)
        self.assertTrue(res.verification.exact_match)
        self.assertLess(res.wall_s, 1.0)

    def test_verifiers_catch_violations_strictly(self) -> None:
        # Ising verifier catches wrong claimed energy
        rep_ok = verify_ising_solution([(0, 1, -1.0)], 2, np.array([1, 1]), -1.0)
        self.assertTrue(rep_ok.valid)
        rep_bad = verify_ising_solution([(0, 1, -1.0)], 2, np.array([1, 1]), 0.0)
        self.assertFalse(rep_bad.valid)

        # QUBO verifier catches non-binary entry
        self.assertFalse(verify_qubo_solution(np.eye(2), None, np.array([2, 0]), 4.0).valid)

        # Low-rank QP catches budget violation
        rep_b = verify_low_rank_qp_solution(
            np.eye(2), np.zeros(2), np.array([1, 1]), 1.0,
            lb=np.zeros(2), ub=np.ones(2), weights=np.array([2.0, 2.0]), budget=3.0,
        )
        self.assertFalse(rep_b.valid)

        # Steiner verifier catches shared node violation
        edges = [(1, 2, 1), (2, 3, 1), (2, 4, 1)]
        nets = {1: [1, 3], 2: [2, 4]}
        bad_sol = {1: [(1, 2), (2, 3)], 2: [(2, 4)]}
        self.assertFalse(verify_steiner_packing_solution(edges, nets, bad_sol, 3).valid)

        # Network verifier catches wrong degree
        dem = np.ones((4, 4), dtype=np.int64) - np.eye(4, dtype=np.int64)
        bad_arcs = [(0, 1), (1, 2), (2, 3), (3, 0)]
        self.assertFalse(verify_network_qap_solution(4, bad_arcs, dem, 2, 2, 10).valid)


if __name__ == "__main__":
    unittest.main()
