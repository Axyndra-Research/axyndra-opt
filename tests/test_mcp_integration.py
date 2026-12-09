"""End-to-end automated integration test for `axyndra-opt-mcp` over real subprocess stdio JSON-RPC 2.0.

Demonstrates:
  1. Full MCP handshake (`initialize` -> `notifications/initialized` -> `tools/list`).
  2. Live verified `< 1 s` low-rank RAG/allocation solve (`solve_low_rank_qp`).
  3. Live verified `< 1 s` 3D grid node-disjoint routing solve (`solve_steiner_packing`).
  4. Honest dense full-rank PSD negative-control gate via `detect_structure`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import unittest
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = PKG_ROOT / "mcp_server.py"


class TestAxyndraOptMcpIntegration(unittest.TestCase):
    def _rpc(self, proc: subprocess.Popen[str], req: dict) -> dict:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        self.assertTrue(line, "MCP server closed stdout unexpectedly")
        return json.loads(line)

    def test_mcp_stdio_end_to_end_subsecond_verified_solves(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, str(SERVER_SCRIPT)],
            cwd=str(PKG_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            # 1. Initialize + tools/list
            init_r = self._rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            self.assertEqual(init_r["result"]["serverInfo"]["name"], "axyndra-opt-mcp")
            assert proc.stdin is not None
            proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            proc.stdin.flush()

            tl_r = self._rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            names = {t["name"] for t in tl_r["result"]["tools"]}
            self.assertEqual(
                names,
                {"detect_structure", "solve_low_rank_qp", "solve_ising_qubo", "solve_network_qap", "solve_steiner_packing", "pack_rag_context"},
            )

            # 2. Sub-second verified low-rank allocation / RAG packing solve
            #    (first call warms Python/SciPy/CUDA runtime; second call verifies steady-state < 1.0s RPC)
            rng = np.random.default_rng(42)
            N, r = 40, 5
            E = rng.standard_normal((r, N))
            E /= np.linalg.norm(E, axis=0, keepdims=True)
            Q = (0.5 * (E.T @ E)).tolist()
            c = (-rng.uniform(1.0, 3.0, size=N)).tolist()
            w = rng.integers(50, 150, size=N).tolist()

            _ = self._rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 30,
                    "method": "tools/call",
                    "params": {
                        "name": "solve_low_rank_qp",
                        "arguments": {"Q": Q, "c": c, "weights": w, "budget": 900.0},
                    },
                },
            )
            t0 = time.perf_counter()
            alloc_r = self._rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "solve_low_rank_qp",
                        "arguments": {"Q": Q, "c": c, "weights": w, "budget": 900.0},
                    },
                },
            )
            dt_alloc = time.perf_counter() - t0
            self.assertFalse(alloc_r["result"]["isError"])
            alloc_payload = json.loads(alloc_r["result"]["content"][0]["text"])
            self.assertTrue(alloc_payload["verification"]["valid"])
            self.assertEqual(alloc_payload["structure"]["numerical_rank"], r)
            self.assertLess(alloc_payload["wall_s"], 1.0)
            self.assertLess(dt_alloc, 1.0)
            print(f"\n[MCP ALLOC] engine={alloc_payload['engine']} obj={alloc_payload['objective']:.3f} valid=True wall={alloc_payload['wall_s']:.3f}s (rpc={dt_alloc:.3f}s)")

            # 3. Sub-second verified 3D grid routing solve (warm steady-state after one-time NVRTC JIT)
            sx, sy, sz = 4, 4, 2
            def nid(x, y, z): return z * 16 + y * 4 + x + 1
            edges = []
            for z in range(sz):
                for y in range(sy):
                    for x in range(sx):
                        u = nid(x, y, z)
                        if x + 1 < sx: edges.append([u, nid(x + 1, y, z), 1])
                        if y + 1 < sy: edges.append([u, nid(x, y + 1, z), 1])
                        if z + 1 < sz: edges.append([u, nid(x, y, z + 1), 1])
            nets = {"1": [nid(0, 0, 0), nid(3, 3, 0)], "2": [nid(3, 0, 1), nid(0, 3, 1)], "3": [nid(1, 0, 0), nid(2, 3, 1)]}

            # First call compiles NVRTC kernel once; second call verifies steady-state < 1.0s RPC latency
            _ = self._rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "solve_steiner_packing",
                        "arguments": {"edges": edges, "nets": nets, "lns_time_budget_s": 0.3, "global_milp_limit_s": 0.3},
                    },
                },
            )
            t1 = time.perf_counter()
            route_r = self._rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "solve_steiner_packing",
                        "arguments": {"edges": edges, "nets": nets, "lns_time_budget_s": 0.3, "global_milp_limit_s": 0.3},
                    },
                },
            )
            dt_route = time.perf_counter() - t1
            self.assertFalse(route_r["result"]["isError"])
            route_payload = json.loads(route_r["result"]["content"][0]["text"])
            self.assertTrue(route_payload["verification"]["valid"])
            self.assertTrue(route_payload["proven_optimal"])
            self.assertLess(route_payload["wall_s"], 1.0)
            self.assertLess(dt_route, 1.0)
            print(f"[MCP ROUTE] cost={route_payload['objective']} opt={route_payload['proven_optimal']} valid=True wall={route_payload['wall_s']:.3f}s (rpc={dt_route:.3f}s)")

            # 4. Honest dense full-rank PSD negative-control guard over MCP
            A_full = rng.standard_normal((64, 64))
            Q_full = (A_full.T @ A_full + np.eye(64)).tolist()
            struct_r = self._rpc(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "detect_structure", "arguments": {"Q": Q_full}},
                },
            )
            self.assertFalse(struct_r["result"]["isError"])
            struct_payload = json.loads(struct_r["result"]["content"][0]["text"])
            self.assertEqual(struct_payload["gate_warning"], "dense_full_rank_psd")
            self.assertEqual(struct_payload["recommended_engine"], "fast_coordinate_descent")
        finally:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
