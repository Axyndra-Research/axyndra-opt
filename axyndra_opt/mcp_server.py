"""`axyndra-opt-mcp`: Zero-dependency local MCP (Model Context Protocol) JSON-RPC 2.0 stdio server.

Exposes Axyndra Research's GPU+Exact hybrid combinatorial solvers as typed tools for local AI
agents (`sglang` / `vLLM` / Ollama / Antigravity / Cursor / Claude Desktop):
  - `detect_structure`       : Classify quadratic matrix (sparse / low-rank / dense-PSD honest guard)
  - `solve_low_rank_qp`      : Constrained low-rank QP / portfolio / diversity-constrained RAG packing
  - `solve_ising_qubo`       : Sparse Ising / QUBO via GPU 4L-RG-v2 + CorrTunnel + AEG self-gate
  - `solve_network_qap`      : 2-in/2-out directed min-congestion network design (GPU PT + HiGHS MILP)
  - `solve_steiner_packing`  : Node-disjoint Steiner tree packing (GPU Dreyfus-Wagner + Global MILP)

Every tool response includes an independent zero-shared-code exact `verification` report.
Implements standard MCP JSON-RPC 2.0 over newline-delimited stdin/stdout with zero third-party
MCP framework dependencies.
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any

import numpy as np

from .api import (
    detect_structure,
    solve_ising,
    solve_low_rank_qp,
    solve_network_qap,
    solve_qubo,
    solve_steiner_packing,
)
from .rag import pack_rag_context

SERVER_INFO = {
    "name": "axyndra-opt-mcp",
    "version": "0.3.1",
}

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "detect_structure",
        "description": (
            "Analyze a symmetric quadratic matrix Q to detect sparsity, numerical rank, and PSD structure, "
            "returning the recommended solver engine (including the honest dense full-rank PSD gate)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "Q": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "N x N symmetric matrix"},
            },
            "required": ["Q"],
        },
    },
    {
        "name": "solve_low_rank_qp",
        "description": (
            "Minimize 0.5 x^T Q x + c^T x over integer box/budget/sum constraints using auto-rank "
            "Spectral-Factor-LP + GPU polish (or exact MILP / fast O(N) coordinate descent for dense PSD bowls). "
            "Supports portfolio allocation and diversity-constrained RAG/context packing. Returns exact verification."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "Q": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "c": {"type": "array", "items": {"type": "number"}},
                "lb": {"type": "array", "items": {"type": "integer"}},
                "ub": {"type": "array", "items": {"type": "integer"}},
                "weights": {"type": "array", "items": {"type": "number"}},
                "budget": {"type": "number"},
                "min_sum": {"type": "number"},
                "max_sum": {"type": "number"},
                "seed": {"type": "integer", "default": 2026},
            },
            "required": ["Q", "c"],
        },
    },
    {
        "name": "solve_ising_qubo",
        "description": (
            "Minimize a sparse Ising Hamiltonian (via n_vars + edges) or binary QUBO (via Q + c) "
            "using RTX 4090 GPU 4L-RG-v2 + AEG self-gate, returning an independently verified solution."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "n_vars": {"type": "integer"},
                "edges": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "description": "List of [u, v, weight] couplings (for Ising mode)",
                },
                "h": {"type": "array", "items": {"type": "number"}},
                "Q": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "N x N QUBO matrix (for QUBO mode)"},
                "c": {"type": "array", "items": {"type": "number"}},
                "budget_s": {"type": "number", "default": 0.5},
                "seed": {"type": "integer", "default": 2026},
            },
        },
    },
    {
        "name": "solve_network_qap",
        "description": (
            "Design a strongly connected 2-in/2-out directed network (4 <= N <= 24) minimizing exact "
            "integral multicommodity max-edge congestion via Warp-Native Primal-Dual GPU PT + HiGHS MILP."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "demands": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}, "description": "N x N integer traffic demand matrix"},
                "gpu_time_s": {"type": "number", "default": 0.5},
                "polish_time_s": {"type": "number", "default": 0.5},
                "seed": {"type": "integer", "default": 2026},
            },
            "required": ["demands"],
        },
    },
    {
        "name": "solve_steiner_packing",
        "description": (
            "Find minimum-cost node-disjoint Steiner trees connecting each net's terminals on a unit-weight "
            "graph using Single-Launch GPU Exact Dreyfus-Wagner + Global MILP, with exact verification."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "edges": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3},
                    "description": "Undirected edges [u, v] or [u, v, weight=1]",
                },
                "nets": {
                    "type": "object",
                    "additionalProperties": {"type": "array", "items": {"type": "integer"}},
                    "description": "Mapping net_id (string/int) -> list of terminal node IDs (2..6 terminals)",
                },
                "lns_time_budget_s": {"type": "number", "default": 0.5},
                "global_milp_limit_s": {"type": "number", "default": 0.5},
                "seed": {"type": "integer", "default": 2026},
            },
            "required": ["edges", "nets"],
        },
    },
    {
        "name": "pack_rag_context",
        "description": (
            "Select a proven-optimal, diverse, token-budgeted subset of retrieved RAG chunks "
            "using anisotropy-debiased exact sparse QKP via HiGHS MILP (default, ~6-16 ms/query on CPU, "
            "validated on N=800 held-out HotpotQA + Qwen3-4B) or raw low-rank GPU/CPU QKP, with exact verification."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "chunks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "text": {"type": "string"},
                            "score": {"type": "number"},
                            "tokens": {"type": "integer"},
                            "embedding": {"type": "array", "items": {"type": "number"}},
                        },
                        "required": ["text"],
                    },
                    "description": "Retrieved candidate chunks (embeddings & tokens optional; zero-dep fallbacks built in).",
                },
                "token_budget": {"type": "integer", "description": "Hard maximum token budget for packed context."},
                "diversity_weight": {"type": "number", "default": 0.5, "description": "Redundancy penalty weight >= 0."},
                "anisotropy_debiasing": {"type": "boolean", "default": True, "description": "Strip transformer cone-anisotropy floor and solve exact sparse QKP via HiGHS MILP."},
                "min_chunks": {"type": "integer"},
                "max_chunks": {"type": "integer"},
                "preserve_order": {"type": "string", "enum": ["relevance", "original"], "default": "relevance"},
                "seed": {"type": "integer", "default": 2026},
            },
            "required": ["chunks", "token_budget"],
        },
    },
]


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute one MCP tool call and return a JSON-serializable payload."""
    if name == "detect_structure":
        prof = detect_structure(np.asarray(args["Q"], dtype=np.float64))
        return prof.to_dict()

    if name == "solve_low_rank_qp":
        res = solve_low_rank_qp(
            np.asarray(args["Q"], dtype=np.float64),
            np.asarray(args["c"], dtype=np.float64),
            lb=None if "lb" not in args else np.asarray(args["lb"], dtype=np.int64),
            ub=None if "ub" not in args else np.asarray(args["ub"], dtype=np.int64),
            weights=None if "weights" not in args else np.asarray(args["weights"], dtype=np.float64),
            budget=args.get("budget"),
            min_sum=args.get("min_sum"),
            max_sum=args.get("max_sum"),
            seed=int(args.get("seed", 2026)),
        )
        out = res.to_summary_dict()
        out["solution"] = [int(v) for v in res.solution.tolist()]
        return out

    if name == "solve_ising_qubo":
        if "Q" in args:
            res = solve_qubo(
                np.asarray(args["Q"], dtype=np.float64),
                c=None if "c" not in args else np.asarray(args["c"], dtype=np.float64),
                budget_s=float(args.get("budget_s", 0.5)),
                seed=int(args.get("seed", 2026)),
            )
        else:
            edges = [(int(e[0]), int(e[1]), float(e[2])) for e in args["edges"]]
            res = solve_ising(
                int(args["n_vars"]),
                edges,
                h=None if "h" not in args else np.asarray(args["h"], dtype=np.float64),
                budget_s=float(args.get("budget_s", 0.5)),
                seed=int(args.get("seed", 2026)),
            )
        out = res.to_summary_dict()
        out["solution"] = [int(v) for v in res.solution.tolist()]
        return out

    if name == "solve_network_qap":
        res = solve_network_qap(
            np.asarray(args["demands"], dtype=np.int64),
            gpu_time_s=float(args.get("gpu_time_s", 0.5)),
            polish_time_s=float(args.get("polish_time_s", 0.5)),
            seed=int(args.get("seed", 2026)),
        )
        out = res.to_summary_dict()
        out["solution"] = res.solution
        return out

    if name == "solve_steiner_packing":
        edges = [(int(e[0]), int(e[1]), int(e[2]) if len(e) >= 3 else 1) for e in args["edges"]]
        nets = {int(k): [int(v) for v in vs] for k, vs in args["nets"].items()}
        res = solve_steiner_packing(
            edges=edges,
            nets=nets,
            lns_time_budget_s=float(args.get("lns_time_budget_s", 0.5)),
            global_milp_limit_s=float(args.get("global_milp_limit_s", 0.5)),
            seed=int(args.get("seed", 2026)),
        )
        out = res.to_summary_dict()
        out["solution"] = {str(k): [[int(u), int(v)] for u, v in es] for k, es in res.solution.items()}
        return out

    if name == "pack_rag_context":
        res = pack_rag_context(
            args["chunks"],
            token_budget=int(args["token_budget"]),
            diversity_weight=float(args.get("diversity_weight", 0.5)),
            anisotropy_debiasing=bool(args.get("anisotropy_debiasing", True)),
            min_chunks=None if "min_chunks" not in args else int(args["min_chunks"]),
            max_chunks=None if "max_chunks" not in args else int(args["max_chunks"]),
            preserve_order=str(args.get("preserve_order", "relevance")),
            seed=int(args.get("seed", 2026)),
        )
        return res.to_dict()

    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or (msg_id is None and method.startswith("notifications/")):
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            t_name = str(params["name"])
            t_args = dict(params.get("arguments") or {})
            payload = dispatch_tool(t_name, t_args)
            result = {
                "content": [{"type": "text", "text": json.dumps(payload)}],
                "isError": False,
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}
    except Exception as exc:
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc), "trace": traceback.format_exc(limit=4)})}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def main() -> None:
    """Run newline-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
