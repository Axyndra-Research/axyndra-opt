"""Unit & subprocess MCP integration tests for `axyndra_opt.rag` (`v0.3.1`)."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from axyndra_opt import RagPackResult, pack_rag_context


@dataclass
class _MockLangChainDoc:
    page_content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class _MockLlamaNode:
    text: str
    score: float
    embedding: list[float]
    node_id: str = "node_0"

    def get_content(self) -> str:
        return self.text


class TestRagContextPacking(unittest.TestCase):
    def _make_multihop_corpus(self, n_chunks: int = 80, n_topics: int = 8, seed: int = 42):
        rng = np.random.default_rng(seed)
        centers = rng.normal(size=(n_topics, 16))
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        chunks = []
        # Make topic 0 over-represented with slightly higher raw relevance (classic RAG redundancy trap!)
        for i in range(n_chunks):
            topic = 0 if i < n_chunks // 2 else (1 + (i % (n_topics - 1)))
            emb = centers[topic] + 0.08 * rng.normal(size=16)
            emb /= np.linalg.norm(emb)
            score = (0.95 - 0.002 * i) if topic == 0 else (0.86 - 0.002 * (i % 10))
            toks = int(rng.integers(90, 210))
            chunks.append({
                "id": f"doc_{i}_t{topic}",
                "text": f"Evidence paragraph {i} covering subtopic {topic}.",
                "score": float(score),
                "tokens": toks,
                "embedding": emb.tolist(),
                "topic": topic,
            })
        return chunks

    def test_1_multihop_diversity_beats_greedy_and_verifies(self) -> None:
        chunks = self._make_multihop_corpus(n_chunks=80, n_topics=8, seed=42)
        budget = 1600
        res = pack_rag_context(chunks, token_budget=budget, diversity_weight=0.6, device="auto", seed=42)
        self.assertIsInstance(res, RagPackResult)
        self.assertTrue(res.verification.valid)
        self.assertTrue(res.verification.exact_match)
        self.assertLessEqual(res.total_tokens, budget)
        self.assertGreater(len(res.selected_indices), 4)

        # Compare multi-hop subtopic coverage against Greedy Top-k
        greedy_order = sorted(range(len(chunks)), key=lambda i: -chunks[i]["score"])
        g_sel, g_tok = [], 0
        for i in greedy_order:
            if g_tok + chunks[i]["tokens"] <= budget:
                g_sel.append(i)
                g_tok += chunks[i]["tokens"]
        cov_axy = len({chunks[i]["topic"] for i in res.selected_indices})
        cov_greedy = len({chunks[i]["topic"] for i in g_sel})
        self.assertGreater(cov_axy, cov_greedy)

    def test_2_zero_dep_text_only_and_exact_milp_knapsack(self) -> None:
        texts = [
            "CUDA NVRTC compiles PTX kernels at runtime without nvcc.",
            "CUDA NVRTC compiles PTX kernels at runtime without nvcc installed.",
            "HiGHS solves exact linear and mixed-integer programs with dual bounds.",
            "Kagome Heisenberg spin liquids exhibit geometric triangle frustration.",
            "Portfolio covariance matrices have low numerical rank in rolling windows.",
        ]
        res_div = pack_rag_context(texts, token_budget=40, diversity_weight=0.7, device="cpu")
        self.assertTrue(res_div.verification.valid)
        self.assertLessEqual(res_div.total_tokens, 40)

        # diversity_weight=0.0 routes to exact HiGHS MILP (proven_optimal=True)
        res_opt = pack_rag_context(
            texts, scores=[0.9, 0.85, 0.8, 0.75, 0.7], token_counts=[20, 20, 15, 15, 10],
            token_budget=35, diversity_weight=0.0, device="cpu",
        )
        self.assertTrue(res_opt.verification.valid)
        self.assertTrue(res_opt.metadata["proven_optimal"])
        self.assertLessEqual(res_opt.total_tokens, 35)

    def test_3_langchain_llamaindex_and_openai_messages(self) -> None:
        docs = [
            _MockLangChainDoc("Alpha content about GPU optimization.", {"id": "lc_1", "score": 0.92, "tokens": 120, "embedding": [1.0, 0.0, 0.0, 0.0]}),
            _MockLangChainDoc("Duplicate alpha content about GPU.", {"id": "lc_2", "score": 0.90, "tokens": 120, "embedding": [0.99, 0.05, 0.0, 0.0]}),
            _MockLangChainDoc("Beta content about exact MILP certification.", {"id": "lc_3", "score": 0.85, "tokens": 120, "embedding": [0.0, 1.0, 0.0, 0.0]}),
        ]
        res = pack_rag_context(docs, token_budget=250, diversity_weight=0.8, device="cpu")
        self.assertEqual(set(res.selected_ids), {"lc_1", "lc_3"})
        msgs = res.to_openai_messages("Summarize the methods")
        self.assertEqual(len(msgs), 2)
        self.assertIn("Alpha content", msgs[1]["content"])
        self.assertIn("Beta content", msgs[1]["content"])

        nodes = [
            _MockLlamaNode("Node A text", 0.95, [1.0, 0.0, 0.0], "n_a"),
            _MockLlamaNode("Node B text", 0.93, [0.99, 0.01, 0.0], "n_b"),
            _MockLlamaNode("Node C text", 0.88, [0.0, 0.0, 1.0], "n_c"),
        ]
        res_ll = pack_rag_context(nodes, token_budget=250, token_counts=[120, 120, 120], diversity_weight=0.8, device="cpu")
        self.assertEqual(set(res_ll.selected_ids), {"n_a", "n_c"})

    def test_4_cpu_explicit_fallback_matches_quality(self) -> None:
        chunks = self._make_multihop_corpus(n_chunks=48, n_topics=6, seed=77)
        res_cpu = pack_rag_context(chunks, token_budget=1100, diversity_weight=0.6, device="cpu", seed=77)
        self.assertEqual(res_cpu.device, "cpu")
        self.assertTrue(res_cpu.verification.valid)
        self.assertLessEqual(res_cpu.total_tokens, 1100)

    def test_5_mcp_subprocess_pack_rag_context(self) -> None:
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.Popen(
            [sys.executable, "-B", str(root / "mcp_server.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(root),
        )
        assert proc.stdin and proc.stdout
        try:
            chunks = self._make_multihop_corpus(n_chunks=24, n_topics=4, seed=99)
            reqs = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "pack_rag_context",
                        "arguments": {
                            "chunks": [{k: v for k, v in ch.items() if k != "topic"} for ch in chunks],
                            "token_budget": 700,
                            "diversity_weight": 0.6,
                            "seed": 99,
                        },
                    },
                },
            ]
            for r in reqs:
                proc.stdin.write(json.dumps(r) + "\n")
            proc.stdin.flush()
            proc.stdin.close()

            lines = [json.loads(ln) for ln in proc.stdout.read().splitlines() if ln.strip()]
            self.assertEqual(len(lines), 3)
            tool_names = [t["name"] for t in lines[1]["result"]["tools"]]
            self.assertIn("pack_rag_context", tool_names)
            payload = json.loads(lines[2]["result"]["content"][0]["text"])
            self.assertTrue(payload["verification"]["valid"])
            self.assertTrue(payload["metadata"]["anisotropy_debiasing"])
            self.assertTrue(payload["metadata"]["proven_optimal"])
            self.assertLessEqual(payload["total_tokens"], 700)
            self.assertGreaterEqual(payload["n_selected"], 3)
        finally:
            proc.wait(timeout=15)

    def test_6_anisotropic_cone_no_budget_starvation(self) -> None:
        """Simulates real transformer embedding cone anisotropy (diff_cos ~ 0.58, same_cos ~ 0.85)."""
        rng = np.random.default_rng(123)
        cone_axis = np.zeros(32, dtype=np.float64)
        cone_axis[0] = 1.0
        n_topics = 8
        topic_dirs = rng.normal(size=(n_topics, 32))
        topic_dirs[:, 0] = 0.0
        topic_dirs /= np.linalg.norm(topic_dirs, axis=1, keepdims=True)
        # Blend with shared cone axis so unrelated topics have cos ~ 0.58 (like BGE/OpenAI)
        centers = np.sqrt(0.58) * cone_axis[None, :] + np.sqrt(0.42) * topic_dirs

        chunks = []
        for i in range(40):
            topic = 0 if i < 16 else (1 + (i % (n_topics - 1)))
            emb = centers[topic] + 0.08 * rng.normal(size=32)
            emb /= np.linalg.norm(emb)
            score = (0.78 - 0.005 * i) if topic == 0 else (0.72 - 0.004 * (i % 6))
            chunks.append({
                "id": f"cone_{i}_t{topic}",
                "text": f"Anisotropic passage {i} from topic {topic}.",
                "score": float(score),
                "tokens": int(rng.integers(55, 85)),
                "embedding": emb.tolist(),
                "topic": topic,
            })

        # Under generous budget B=900, debiased exact QKP fills >90% with proven optimality,
        # whereas legacy raw cosine QP starves the window due to the 0.58 cone floor.
        res_deb = pack_rag_context(chunks, token_budget=900, diversity_weight=0.5, anisotropy_debiasing=True)
        res_raw = pack_rag_context(chunks, token_budget=900, diversity_weight=0.5, anisotropy_debiasing=False, device="cpu")
        self.assertEqual(res_deb.engine, "debiased_qkp_exact_milp")
        self.assertTrue(res_deb.verification.valid)
        self.assertTrue(res_deb.verification.exact_match)
        self.assertTrue(res_deb.metadata["proven_optimal"])
        self.assertGreater(res_deb.token_utilization, 0.90)
        self.assertGreater(res_deb.token_utilization, res_raw.token_utilization + 0.25)

    def test_7_bm25_scale_and_cardinality_bounds(self) -> None:
        """Verifies scale-adaptive temperature on BM25 scores and exact cardinality constraints."""
        chunks = self._make_multihop_corpus(n_chunks=32, n_topics=6, seed=7)
        bm25_scores = [28.0 - 0.5 * i for i in range(len(chunks))]
        res = pack_rag_context(
            chunks,
            scores=bm25_scores,
            token_budget=1000,
            min_chunks=3,
            max_chunks=4,
            diversity_weight=0.5,
            anisotropy_debiasing=True,
        )
        self.assertTrue(res.verification.valid)
        self.assertTrue(res.verification.exact_match)
        self.assertTrue(res.metadata["proven_optimal"])
        self.assertGreaterEqual(len(res.selected_indices), 3)
        self.assertLessEqual(len(res.selected_indices), 4)
        self.assertLessEqual(res.total_tokens, 1000)

    def test_8_legacy_raw_qp_path_preserved(self) -> None:
        chunks = self._make_multihop_corpus(n_chunks=40, n_topics=6, seed=11)
        res = pack_rag_context(chunks, token_budget=1000, diversity_weight=0.5, anisotropy_debiasing=False, device="cpu")
        self.assertFalse(res.metadata["anisotropy_debiasing"])
        self.assertTrue(res.verification.valid)
        self.assertLessEqual(res.total_tokens, 1000)

    def test_9_affine_score_scale_invariance(self) -> None:
        """Verifies universal T = 0.5 * std(scores) produces identical selections under affine rescaling."""
        chunks = self._make_multihop_corpus(n_chunks=36, n_topics=6, seed=21)
        base_scores = np.array([c["score"] for c in chunks], dtype=np.float64)
        # Simulate compressed E5-like cosine scores (0.4x width + 0.5 shift) and BM25-like scores (25x + 10)
        res_base = pack_rag_context(chunks, scores=base_scores, token_budget=900, diversity_weight=0.5)
        res_e5 = pack_rag_context(chunks, scores=0.4 * base_scores + 0.5, token_budget=900, diversity_weight=0.5)
        res_bm25 = pack_rag_context(chunks, scores=25.0 * base_scores + 10.0, token_budget=900, diversity_weight=0.5)
        self.assertEqual(res_base.selected_indices, res_e5.selected_indices)
        self.assertEqual(res_base.selected_indices, res_bm25.selected_indices)
        self.assertTrue(res_e5.verification.valid and res_e5.metadata["proven_optimal"])


if __name__ == "__main__":
    unittest.main()
