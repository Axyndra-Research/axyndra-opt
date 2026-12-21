# `axyndra-opt` (`v0.4.0`) + `axyndra-opt-mcp`

**Structure-First GPU+Exact Hybrid Combinatorial Optimization** (MIT License — [Axyndra Research](https://axyndra-research.org/)).

Zero C++ build toolchain required: CUDA kernels compile at runtime via NVRTC, pair with exact HiGHS LP/MILP certification, automatically gate out dense full-rank negative regimes, and run an **independent zero-shared-code exact verifier** on every returned solution.

---

## Engines Unified Behind One Typed API

| Entrypoint | Core Engine | Structural Sweet Spot | Honest Failure / Self-Gate Boundary |
|---|---|---|---|
| `solve_ising` / `solve_qubo` | Native CUDA `CorrCore`/`CorrTunnel` + `4L-RG-v2` + `AEGSelfGate` + **`Q10-E001` Topology Auto-Router** | Sparse 2D/3D/Chimera lattices (`corrtunnel_pt`/`corrtunnel_dsb`), scale-free hubs (`corrtunnel_pt`), dense ER/SK (`corrtunnel_dsb` + AEG), expanders/rewired SW (`pure_adapt_pt`); scales to `4.19M` spins | Dense SK-like graphs (`AEG` disables coarsening -> pure GPU PT); rewired/expander graphs route directly to `pure_adapt_pt` |
| `pack_rag_context` / `solve_low_rank_qp` / `solve_portfolio` | **Anisotropy-Debiased Exact Sparse QKP (HiGHS MILP, `~6–16 ms`, `100%` proven optimal)** + Auto-Rank `Spectral-Factor-LP` + 5 Warp Exact-`int64` CUDA Kernels + Exact CPU Fallback | Drop-in RAG context packing for real anisotropic transformer embeddings (BGE/OpenAI/Cohere; dicts, LangChain, LlamaIndex, OpenAI messages — CPU or CUDA) & multi-period portfolios (`rank << N`) | Loose non-binding RAG budgets (`B >= 900`, converges with Greedy/MMR); dense full-rank PSD bowls (`Q06-E004B`, `0/192`) -> **auto-routed to fast `O(N)` coordinate descent** |
| `solve_network_qap` | Warp-Native Primal-Dual GPU PT + QAP Vertex-Swap + Exact HiGHS LP/MILP | Directed 2-in/2-out min-congestion network topology & QAP design (`4 <= N <= 24`, up to `1.36M` digraphs/s) | `network24` (`+0.27%` above BKV); exact integral MILP scaling beyond `N = 24` |
| `solve_steiner_packing` | Single-Launch Block-Sync CUDA Exact Dreyfus-Wagner + Exact Red-Sea Plateau Parting + Sub-Cluster Ruin-and-Recreate + Global MILP | Node-disjoint Steiner tree packing on 3D VLSI grids (`t <= 6` terminals/net, up to `50,000` nodes) | Non-unit arbitrary edge weights require weighted spanning-tree extraction; 15/190 congested switchboxes trail 600–5,437 s PRs by `+1..+2` |

---

## Verified ZIB-QOBLIB Triple Crown (Single Consumer RTX 4090, Zero Reference Leakage)

| Track | Live PR | CI Verified | vs. `main` | vs. All Open PRs | Proven Opt. | Headline Margin |
|---|---|---:|---|---|---:|---|
| **`08-network`** | [PR #109](https://github.com/ZIB-AOPT/QOBLIB/pull/109) | `13/13` | `10` new, `3` tie | **`10/10` #1** (`net14..23`) | `0` | Up to **`-20,302` (`-3.08%`)** (`network24` `+0.27%`) |
| **`06-portfolio`** | [PR #110](https://github.com/ZIB-AOPT/QOBLIB/pull/110) | `192/192` | **`192/192` undefeated** | **`84` #1 + `104` tie** (`128/128` undefeated on `a200`/`a400`) | **`24`** | Up to **`-986,875`** (`4` `a050` `l1e-02` trail PR #105) |
| **`04-steiner`** | [PR #111](https://github.com/ZIB-AOPT/QOBLIB/pull/111) | `190/190` | `147` first open, `2` imp., `39` tie, `2` `+1` | **`22` #1 + `153` tie** (`175/190` ≥ all PRs) | **`10`** | Up to **`-3`** vs. PR #88 (`-18` vs. PR #62), **`19.7 s` mean** (vs. `600–5,437 s`) |

---

## Quickstart & 25-Second Reproducibility Benchmark

```bash
pip install axyndra-opt

# 1. Inspect hardware + NVRTC runtime (Linux x86_64/aarch64 & Windows)
axyndra-opt info

# 2. Run 5-regime GPU+Exact verification benchmark (7.51s Linux RTX 3090 / 16.47s Win RTX 4090)
axyndra-opt bench
```

Verified `axyndra-opt bench` output on a single NVIDIA RTX 4090 (`23.35 s` total):
```text
[1/5] Sparse Ising 64x64    | engine=pt_icm_rg                | obj=   -5760.0 | valid=True |  1.87s
[2/5] Low-Rank RAG (r=16)   | engine=spectral_factor_lp_gpu   | obj=  -119.365 | valid=True |  0.42s
[3/5] Dense PSD Guard       | engine=fast_coordinate_descent  | obj=   -75.895 | gate=dense_full_rank_psd |  0.01s
[4/5] Network QAP (N=12)    | engine=warp_primal_dual_pt_milp | obj=    626824 | valid=True | 16.36s
[5/5] 3D Steiner (288n, 5K) | engine=gpu_dw_ruin_recreate_milp | obj=        94 | opt=False |  4.47s
ALL 5/5 BENCHMARKS PASSED INDEPENDENT EXACT VERIFICATION in 23.35s.
```

### Drop-In Proven-Optimal RAG Context-Window Packing (`v0.3.1`, CPU or CUDA)

**New in `v0.3.1` (`anisotropy_debiasing=True` + universal scale-invariant `T = 0.5 * std(scores)`):** Real transformer embeddings (`BGE`, `E5`, `OpenAI`, `Cohere`) live in a narrow cone where unrelated passages still have cosine similarity `~0.56–0.78`. Naive pairwise cosine QPs starve large token windows (`22.6%` utilization at `B=900`). `v0.3.1` automatically strips the empirical off-diagonal cone floor ($\tau = \mu_{\text{off}} + 1.2\sigma_{\text{off}}$), applies scale-invariant length-calibrated excess relevance ($T = 0.5\,\sigma(s)$ — invariant to affine score rescaling across BGE, compressed-cone E5, BM25, and reranker logits), and solves the resulting sparse Binary Quadratic Knapsack Problem to **100% proven global optimality** via HiGHS MILP in **`6–16 ms/query` on CPU** (no GPU required; large `N > 120` pools automatically dispatch to GPU/CPU `Spectral-Factor-LP`).

**Verified across `2,200` untouched held-out multi-hop QA questions (2 embedders × 2 datasets, deterministic `Qwen/Qwen3-4B`, zero dev leakage):**
- **HotpotQA × `BAAI/bge-small-en-v1.5` (`N = 800`, constrained `B ∈ {220, 380}`):** beats **Greedy Top-$k$** (`+2.19 pp` EM `p=0.0115`, `+2.56 pp` F1 `p=0.0011`), beats **strongest MMR ($\lambda=0.70$)** (`+2.06 pp` EM `p=0.0096`, `+2.12 pp` F1 `p=0.0135`), and rescues **raw cosine QP (`v0.2.0`)** (`+8.88 pp` EM `p=2.0e-12`, `+8.81 pp` F1 `p=1.6e-11`).
- **MuSiQue 2/3/4-hop × `BAAI/bge-small-en-v1.5` (`N = 400`, zero retuning):** beats **every baseline on All-Hops at all 3 budgets** (`+4.0–17.0 pp`, `p<=0.0365`, `2.1×–2.2×` Greedy on 4-hop) and beats **every baseline on end-to-end EM at tight `B=260`** (`+3.25–8.25 pp`, `p<=0.041`).
- **HotpotQA × `intfloat/e5-small-v2` (`N = 400`, extreme `0.78` cone, `Q09-E004`):** scale-invariant `T = 0.5 * std(scores)` auto-adapts (`tau = 0.853`, `1.3×–2.8×` faster HiGHS solve), beats fixed `T = 0.04` (`+3.38 pp` Sents `p=0.0021`), and beats **MMR ($\lambda=0.70$)** by `+4.25 pp` Titles (`p=0.0046`), `+6.62 pp` Sents (`p=1.8e-5`), and **`+2.44 pp` F1 (`p=0.0367`)**, with zero regression on untouched BGE (`N = 200`, `+4.55 pp` F1 vs MMR at `B=380`, `p=0.0487`).
- **Honest boundaries:** at loose non-binding budgets (`B = 900`), exact QKP, Greedy, and MMR converge near ceiling; on 3/4-hop MuSiQue at longer budgets, non-thinking `Qwen3-4B` hits its reader reasoning ceiling.

Accepts plain dicts, LangChain `Document` objects, LlamaIndex `NodeWithScore` objects, or raw strings:

```python
from axyndra_opt import pack_rag_context

# Works with dicts, LangChain Documents, or LlamaIndex NodeWithScore objects
packed = pack_rag_context(
    retrieved_chunks,          # [{"id": ..., "text": ..., "score": ..., "tokens": ..., "embedding": ...}]
    token_budget=380,
    diversity_weight=0.5,      # default: HotpotQA N=800 validated weight (anisotropy_debiasing=True)
)
assert packed.verification.valid and packed.metadata["proven_optimal"]
messages = packed.to_openai_messages("Synthesize all evidence across subtopics.")
print(packed.engine, f"{packed.total_tokens}/{packed.token_budget} toks", f"{packed.wall_s*1e3:.1f}ms")
```

Also exposed natively as the 6th tool (`pack_rag_context`) in `axyndra-opt-mcp` over stdio JSON-RPC 2.0 (`anisotropy_debiasing=true` by default).

### Low-Level Python API Example (`solve_low_rank_qp`)

```python
import numpy as np
from axyndra_opt import solve_low_rank_qp

rng = np.random.default_rng(0)
# 250 candidate chunks, 16-dim normalized embeddings -> rank-16 redundancy Gram matrix Q
E = rng.standard_normal((16, 250))
E /= np.linalg.norm(E, axis=0, keepdims=True)
Q = 0.8 * (E.T @ E)
relevance = rng.uniform(0.5, 3.0, size=250)
token_costs = rng.integers(50, 250, size=250).astype(float)

res = solve_low_rank_qp(
    Q, -relevance,
    lb=np.zeros(250), ub=np.ones(250),
    weights=token_costs, budget=4000.0,
)
assert res.verification.valid
print(res.engine, res.objective, res.structure.numerical_rank, f"{res.wall_s:.3f}s")
```

Run the full 30-seed multi-hop RAG context-packing benchmark (`examples/rag_context_packing_bench.py`):
- Beats Greedy Top-$k$ & Carbonell–Goldstein `MMR` **30/30** with **2.5×–2.9× higher multi-hop subtopic coverage** (`50%–55%` vs `18%–22%`).
- Beats strong `MMR + 1-flip/swap CD` local search **24W / 5T / 1L** across unseen seeds (`N=120`: `p=0.0156` in `0.099 s`; `N=250`: `p=0.0039` in `0.226 s`; `N=400`: `p=0.0117` in `0.499 s`), while cleanly triggering `dense_full_rank_psd` (`0.025 s`) on full-rank uncorrelated negative controls.

### Local AI Agent MCP Sidecar (`axyndra-opt-mcp`)

Zero extra MCP dependencies (pure stdlib JSON-RPC 2.0 over `stdio`). Point Antigravity, Cursor, Claude Desktop, or any local `sglang`/`vLLM`/Ollama MCP host to:

```json
{
  "mcpServers": {
    "axyndra-opt": {
      "command": "axyndra-opt-mcp"
    }
  }
}
```

Exposed tools: `detect_structure`, `solve_low_rank_qp`, `solve_ising_qubo`, `solve_network_qap`, `solve_steiner_packing` — every response includes exact feasibility verification (`verification.valid == true`). Verified steady-state stdio RPC latency on RTX 4090: **`0.133 s`** (low-rank RAG allocation) and **`0.138 s`** (proven-optimal 3D Steiner routing).

---

## Publications & Links
- **Paper #3 (QOBLIB Triple Crown & `axyndra-opt` — Zenodo Preprint):** https://doi.org/10.5281/zenodo.24985386
- **Paper #2 (Phase Diagrams, `CorrTunnel-RG`, & `Q-Neural` Negative — Zenodo Preprint):** https://doi.org/10.5281/zenodo.24985384
- **Paper #1 (`4L-RG` up to 4.19M Spins — Zenodo Preprint):** https://doi.org/10.5281/zenodo.24962918 (Code Archive: https://doi.org/10.5281/zenodo.24957788)
- **Ising RG Standalone Repo:** https://github.com/Axyndra-Research/axyndra-rg-ising (`v0.2.0`)
- **All Manuscripts & PDFs:** https://github.com/Axyndra-Research/axyndra-papers
- **ZIB-QOBLIB Submissions:** `08-network` ([PR #109](https://github.com/ZIB-AOPT/QOBLIB/pull/109)), `06-portfolio` ([PR #110](https://github.com/ZIB-AOPT/QOBLIB/pull/110)), `04-steiner` ([PR #111](https://github.com/ZIB-AOPT/QOBLIB/pull/111))
- **Proof + Tools Hub:** https://axyndra-research.org/q-genesis/
- **X (Twitter):** https://x.com/axyndraresearch (`@axyndraresearch`)
