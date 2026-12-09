"""Production Drop-In Diversity-Constrained RAG Context-Window Packing (`axyndra_opt.rag`).

Maximizes total query relevance minus pairwise semantic redundancy subject to an exact
LLM token budget:

    max_{x in {0,1}^N}  sum_i r_i x_i  -  lambda * sum_{i < j} cos(e_i, e_j) x_i x_j
    s.t.                sum_i tokens_i x_i <= token_budget,
                        min_chunks <= sum_i x_i <= max_chunks  (optional).

Uses the exact binary identity x_i^2 = x_i to cast this as an exact low-rank PSD quadratic program:
    Q = lambda * E_hat @ E_hat^T  (exact PSD, low-rank!),
    c_i = -r_i - 0.5 * lambda * ||e_hat_i||^2,
solved via `solve_low_rank_qp` (Spectral-Factor-LP + GPU/CPU exact 1-opt & 2-opt swap+fill polish,
with automatic dense full-rank PSD gating and mandatory independent exact verification).

Accepts plain dicts, LangChain `Document` objects, LlamaIndex `NodeWithScore` objects, or raw arrays,
and works identically on CUDA GPUs and CPU-only laptops/servers (zero external NLP dependencies).
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .api import solve_low_rank_qp
from .types import VerificationReport

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def estimate_tokens(text: str) -> int:
    """Fast dependency-free token count approximation (~4 chars/token, clamped >= 1)."""
    if not text:
        return 1
    return max(1, int(math.ceil(len(text) / 4.0)))


def _hashed_tfidf_embeddings(texts: Sequence[str], dim: int = 32) -> np.ndarray:
    """Zero-dependency low-rank hashed character/word trigram embeddings when user provides no vectors."""
    n = len(texts)
    raw = np.zeros((n, dim), dtype=np.float64)
    df = np.zeros(dim, dtype=np.float64)
    for i, txt in enumerate(texts):
        toks = _TOKEN_RE.findall(txt.lower())
        seen: set[int] = set()
        for t in toks:
            h = int(hashlib.blake2b(t.encode("utf-8"), digest_size=4).hexdigest(), 16)
            bucket = h % dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            raw[i, bucket] += sign
            seen.add(bucket)
        for b in seen:
            df[b] += 1.0
    idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
    emb = raw * idf[None, :]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-12)


def _extract_chunk_fields(
    chunk: Any,
    idx: int,
) -> tuple[str, str, float, int | None, np.ndarray | None]:
    """Normalize dict / LangChain Document / LlamaIndex NodeWithScore into (id, text, score, tokens, emb)."""
    if isinstance(chunk, dict):
        cid = str(chunk.get("id", f"chunk_{idx}"))
        text = str(chunk.get("text", chunk.get("page_content", chunk.get("content", ""))))
        score = float(chunk.get("score", chunk.get("relevance", 1.0)))
        tok = chunk.get("tokens", chunk.get("token_count"))
        tokens = None if tok is None else int(tok)
        emb_raw = chunk.get("embedding", chunk.get("vector"))
        emb = None if emb_raw is None else np.asarray(emb_raw, dtype=np.float64)
        return cid, text, score, tokens, emb

    # LangChain Document (`page_content`, `metadata`) or LlamaIndex NodeWithScore (`node`/`get_content`, `score`)
    node = getattr(chunk, "node", chunk)
    if hasattr(node, "get_content") and callable(node.get_content):
        text = str(node.get_content())
    else:
        text = str(getattr(node, "page_content", getattr(node, "text", str(node))))
    meta = getattr(node, "metadata", {}) or {}
    cid = str(getattr(node, "id_", getattr(node, "node_id", meta.get("id", f"chunk_{idx}"))))
    score_attr = getattr(chunk, "score", None)
    if score_attr is None:
        score_attr = meta.get("score", meta.get("relevance", 1.0))
    score = float(score_attr)
    tok = meta.get("tokens", meta.get("token_count"))
    tokens = None if tok is None else int(tok)
    emb_raw = getattr(node, "embedding", meta.get("embedding"))
    emb = None if emb_raw is None else np.asarray(emb_raw, dtype=np.float64)
    return cid, text, score, tokens, emb


@dataclass
class RagPackResult:
    """Verified output of `pack_rag_context`."""

    selected_indices: list[int]
    selected_chunks: list[Any]
    selected_ids: list[str]
    selected_texts: list[str]
    total_tokens: int
    token_budget: int
    token_utilization: float
    relevance_sum: float
    redundancy_sum: float
    net_utility: float
    engine: str
    device: str
    rank: int
    wall_s: float
    verification: VerificationReport
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_context_string(self, separator: str = "\n\n---\n\n") -> str:
        """Render selected chunks as a single prompt-ready context block."""
        return separator.join(self.selected_texts)

    def to_openai_messages(
        self,
        query: str,
        *,
        system_prompt: str = "Answer the user's question accurately using only the provided context.",
        separator: str = "\n\n---\n\n",
    ) -> list[dict[str, str]]:
        """Format selected context and query directly as OpenAI/Anthropic-compatible chat messages."""
        ctx = self.to_context_string(separator=separator)
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {query}"},
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_indices": self.selected_indices,
            "selected_ids": self.selected_ids,
            "selected_texts": self.selected_texts,
            "n_selected": len(self.selected_indices),
            "total_tokens": self.total_tokens,
            "token_budget": self.token_budget,
            "token_utilization": round(self.token_utilization, 4),
            "relevance_sum": round(self.relevance_sum, 6),
            "redundancy_sum": round(self.redundancy_sum, 6),
            "net_utility": round(self.net_utility, 6),
            "engine": self.engine,
            "device": self.device,
            "rank": self.rank,
            "wall_s": round(self.wall_s, 6),
            "verification": self.verification.to_dict(),
            "metadata": self.metadata,
        }


def pack_rag_context(
    chunks: Sequence[Any],
    *,
    token_budget: int,
    diversity_weight: float = 0.5,
    scores: Sequence[float] | np.ndarray | None = None,
    embeddings: Sequence[Sequence[float]] | np.ndarray | None = None,
    token_counts: Sequence[int] | np.ndarray | None = None,
    min_chunks: int | None = None,
    max_chunks: int | None = None,
    embedding_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    token_counter: Callable[[str], int] | None = None,
    preserve_order: str = "relevance",
    device: str = "auto",
    seed: int = 2026,
) -> RagPackResult:
    """Select an optimal, diverse, token-budgeted subset of retrieved RAG chunks.

    Parameters
    ----------
    chunks : sequence of dict | LangChain Document | LlamaIndex NodeWithScore | str
        Retrieved candidate chunks. Strings are also accepted directly.
    token_budget : int
        Hard maximum token budget for the packed context window.
    diversity_weight : float, default=0.5
        Pairwise cosine-similarity redundancy penalty `lambda >= 0`.
        Higher values push harder toward distinct subtopics/hops; `0.0` solves exact
        relevance knapsack via HiGHS MILP (`proven_optimal = True`).
    scores, embeddings, token_counts : optional arrays
        Optional overrides for chunk relevance scores, dense embeddings (N, d), and token lengths.
    min_chunks, max_chunks : optional int
        Optional cardinality bounds on number of selected chunks.
    embedding_fn : optional callable(texts) -> np.ndarray (N, d)
        Optional custom embedder when chunks do not already carry embeddings.
    token_counter : optional callable(text) -> int
        Optional custom tokenizer (e.g., `lambda s: len(enc.encode(s))` with tiktoken).
    preserve_order : {"relevance", "original"}
        Ordering of returned `selected_chunks` (default: descending relevance score).
    device : {"auto", "cuda:0", "cpu"}
        Automatically uses CUDA GPU when available, else clean exact CPU fallback.
    """
    n = len(chunks)
    if n == 0:
        empty_v = VerificationReport(
            valid=True,
            verified_objective=0.0,
            claimed_objective=0.0,
            exact_match=True,
            violations=[],
            breakdown={"note": "Empty input."},
        )
        return RagPackResult(
            selected_indices=[], selected_chunks=[], selected_ids=[], selected_texts=[],
            total_tokens=0, token_budget=int(token_budget), token_utilization=0.0,
            relevance_sum=0.0, redundancy_sum=0.0, net_utility=0.0,
            engine="trivial_empty", device="cpu", rank=0, wall_s=0.0, verification=empty_v,
        )

    cids: list[str] = []
    texts: list[str] = []
    sc_list: list[float] = []
    tok_list: list[int] = []
    emb_list: list[np.ndarray | None] = []
    tok_fn = token_counter or estimate_tokens

    for i, ch in enumerate(chunks):
        if isinstance(ch, str):
            cid, text, sc, tok, emb = f"chunk_{i}", ch, 1.0, None, None
        else:
            cid, text, sc, tok, emb = _extract_chunk_fields(ch, i)
        cids.append(cid)
        texts.append(text)
        sc_list.append(sc)
        tok_list.append(tok_fn(text) if tok is None else max(1, int(tok)))
        emb_list.append(emb)

    rel = np.asarray(sc_list if scores is None else scores, dtype=np.float64)
    toks = np.asarray(tok_list if token_counts is None else token_counts, dtype=np.float64)
    assert rel.shape == (n,), f"scores shape {rel.shape} != ({n},)"
    assert toks.shape == (n,), f"token_counts shape {toks.shape} != ({n},)"

    if embeddings is not None:
        E = np.asarray(embeddings, dtype=np.float64)
    elif all(e is not None for e in emb_list):
        E = np.stack([e for e in emb_list if e is not None], axis=0)
    elif embedding_fn is not None:
        E = np.asarray(embedding_fn(texts), dtype=np.float64)
    else:
        E = _hashed_tfidf_embeddings(texts, dim=min(32, max(8, n // 2)))

    # L2-normalize embeddings so E_hat @ E_hat.T is exact cosine similarity
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    E_hat = E / np.maximum(norms, 1e-12)
    gram = E_hat @ E_hat.T  # exact PSD cosine similarity matrix, diag == 1 (or 0 for zero vec)

    lam = max(0.0, float(diversity_weight))
    Q = lam * gram
    # Exact binary identity: 0.5 * x^T (lam * G) x + (-rel - 0.5*lam*diag(G))^T x
    #   == -sum_i rel_i x_i + lam * sum_{i < j} G_ij x_i x_j
    c = -rel - 0.5 * np.diag(Q)

    # Resolve device cleanly (auto -> cuda:0 if torch+CUDA present, else cpu)
    eff_device = device
    if device == "auto":
        try:
            import torch
            eff_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            eff_device = "cpu"

    res = solve_low_rank_qp(
        Q=Q,
        c=c,
        lb=np.zeros(n, dtype=np.int64),
        ub=np.ones(n, dtype=np.int64),
        weights=toks,
        budget=float(token_budget),
        min_sum=None if min_chunks is None else float(min_chunks),
        max_sum=None if max_chunks is None else float(max_chunks),
        seed=seed,
        device=eff_device,
    )

    x = np.asarray(res.solution, dtype=np.int64)
    sel = [int(i) for i in np.flatnonzero(x > 0)]
    if preserve_order == "relevance":
        sel.sort(key=lambda i: (-float(rel[i]), i))
    elif preserve_order != "original":
        raise ValueError(f"preserve_order must be 'relevance' or 'original', got {preserve_order!r}")

    total_toks = int(round(float(np.sum(toks[sel])))) if sel else 0
    rel_sum = float(np.sum(rel[sel])) if sel else 0.0
    if len(sel) >= 2:
        sub_g = gram[np.ix_(sel, sel)]
        red_sum = float(0.5 * (np.sum(sub_g) - np.trace(sub_g)))
    else:
        red_sum = 0.0
    net_util = rel_sum - lam * red_sum

    return RagPackResult(
        selected_indices=sel,
        selected_chunks=[chunks[i] for i in sel],
        selected_ids=[cids[i] for i in sel],
        selected_texts=[texts[i] for i in sel],
        total_tokens=total_toks,
        token_budget=int(token_budget),
        token_utilization=float(total_toks) / max(1.0, float(token_budget)),
        relevance_sum=rel_sum,
        redundancy_sum=red_sum,
        net_utility=net_util,
        engine=res.engine,
        device="cuda" if "gpu" in res.engine else "cpu",
        rank=int(res.metadata.get("rank", res.structure.numerical_rank)),
        wall_s=res.wall_s,
        verification=res.verification,
        metadata={
            "n_candidates": n,
            "diversity_weight": lam,
            "embedding_dim": int(E.shape[1]),
            "problem_class": res.structure.problem_class,
            "recommended_engine": res.structure.recommended_engine,
            "proven_optimal": res.proven_optimal,
        },
    )
