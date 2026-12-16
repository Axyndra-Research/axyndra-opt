# Axyndra Opt

**Choose a set of items, routes or assignments under constraints, then check the solution.**

[Axyndra Research](https://axyndra-research.org/) · [PyPI](https://pypi.org/project/axyndra-opt/) · [MIT license](LICENSE) · [QOBLIB submissions](#qoblib-submissions) · [Reproduce a benchmark](#reproduce-a-benchmark)

`axyndra-opt` is a Python toolkit for combinatorial optimization. It uses the structure of each problem to choose among CPU solvers, CUDA search and hybrid methods. You can inspect the selected engine, constraints and objective through the [Python API](axyndra_opt/api.py) or use a [local MCP server](#local-mcp-server).

## Try it on a CPU

Install the package in a Python 3.10+ environment. The example uses three short passages, hand-picked relevance scores and illustrative token counts. It requires no model download or API key.

```bash
python -m pip install axyndra-opt
axyndra-opt info
```

Suppose a search returns two copies of the same result and one useful detail. The prompt has room for two passages. Which ones should go to the reader?

```python
from axyndra_opt import pack_rag_context

passages = [
    "The rover landed on Tuesday.",
    "The rover landed on Tuesday.",
    "The landing site was Gale Crater.",
]
packed = pack_rag_context(
    passages,
    scores=[0.95, 0.93, 0.87],
    embeddings=[[1, 0], [1, 0], [0, 1]],
    token_counts=[8, 8, 8],
    token_budget=16,
    device="cpu",
)

assert packed.verification.valid and packed.verification.exact_match
print(packed.selected_indices, packed.total_tokens)
print(packed.metadata.get("proven_optimal", False))
messages = packed.to_openai_messages("When and where did the rover land?")
```

The optimal selection is `[0, 2]` at 16 tokens. The redundancy penalty lets the third passage replace a higher-scoring duplicate. In production, pass your tokenizer’s counts and reserve space for message formatting, the question and the answer.

### Read the result

| Field | What it tells you |
| --- | --- |
| `verification.valid` | The solution passed the verifier’s constraint checks. Inspect `verification.violations` on failure. |
| `verification.exact_match` | The verifier’s recomputed objective agrees with the solver’s value within the check’s tolerance. |
| `proven_optimal` | The solver established optimality for the specified objective. For context packing, read this from `packed.metadata`. |

A feasible solution can still leave room for improvement. Even a proven optimum for passage selection can yield a wrong answer from the language model. Evaluate the reader separately.

## Choose an engine

| Task | Python entry point | Where to start |
| --- | --- | --- |
| Retrieval-augmented generation (RAG) | [`pack_rag_context`](axyndra_opt/rag.py) | Small candidate pools use a sparse quadratic knapsack formulation and HiGHS on CPU. |
| Quadratic programs and portfolios | `solve_low_rank_qp`, `solve_portfolio` | Low numerical rank can reduce the cost of scoring portfolios. Dense full-rank positive semidefinite problems may route to coordinate descent. |
| Ising and binary quadratic optimization | `solve_ising`, `solve_qubo` | Sparse interactions can benefit from graph coarsening. The Ising solver can disable coarsening for dense graphs. |
| Network design | `solve_network_qap` | Search directed networks with two incoming and two outgoing edges per node. Routing checks do not establish the best possible topology. |
| Steiner tree packing | `solve_steiner_packing` | Route node-disjoint nets. The reported tests use unit edge costs and at most six terminals per net. |

For GPU paths, use a compatible NVIDIA driver and CUDA-enabled PyTorch. CUDA kernels compile at runtime through NVRTC. Check the [package dependencies](pyproject.toml) and inspect [the result types](axyndra_opt/types.py) before integrating a solver.

### Context packing details

The packer accepts strings, dictionaries, LangChain documents and LlamaIndex nodes with scores. Pass an embedding for each candidate to use your retriever’s geometry. Otherwise, the packer can compute a local hashed text representation.

With the v0.3.1 defaults, pools of up to 120 passages use the CPU solver. It estimates the background similarity of the pool and penalizes pairs above that threshold. The default relevance temperature scales with the spread of the scores. See the [implementation](axyndra_opt/rag.py) for clipping, length weighting and solver time limits.

Larger pools, or `anisotropy_debiasing=False`, use the raw cosine matrix and the quadratic solver. Changing the route also changes the objective. Compare the selected passages and downstream answers when crossing this threshold.

<details>
<summary>Build a low-rank quadratic problem directly in Python</summary>

This example selects from 250 candidate chunks under a 4,000-token budget. A 16-dimensional embedding defines the pairwise cost matrix.

```python
import numpy as np
from axyndra_opt import solve_low_rank_qp

rng = np.random.default_rng(0)
E = rng.standard_normal((16, 250))
E /= np.linalg.norm(E, axis=0, keepdims=True)
Q = 0.8 * (E.T @ E)
relevance = rng.uniform(0.5, 3.0, size=250)
token_costs = rng.integers(50, 250, size=250).astype(float)

res = solve_low_rank_qp(
    Q, -relevance,
    lb=np.zeros(250), ub=np.ones(250),
    weights=token_costs, budget=4000.0, device="cpu",
)
assert res.verification.valid and res.verification.exact_match
print(res.engine, res.objective, res.structure.numerical_rank, res.proven_optimal)
```

</details>

## Reproduce a benchmark

On a CUDA machine, run the five bundled checks for sparse Ising, low-rank allocation, dense full-rank routing, network design and Steiner packing. The JSON option prints a summary after the progress output.

```bash
axyndra-opt bench --json
```

The [benchmark code](axyndra_opt/cli.py) defines the seeds, checks and inputs. Completion time depends on the GPU, driver, compilation and solver settings. Passing these checks exercises the package on small examples. Reproducing the QOBLIB submissions requires the corresponding benchmark data and submission settings.

To run the [synthetic context-packing study](examples/rag_context_packing_bench.py) from a source checkout with CUDA available, use the repository root.

```bash
python -m pip install -e .
python examples/rag_context_packing_bench.py
```

The script writes `rag_context_packing_results.json` in the current directory. It calls `solve_low_rank_qp` directly and compares three candidate pool sizes across ten seeds each, then checks five full-rank controls. Axyndra reported 24 wins, five ties and one loss on the objective against maximal marginal relevance (MMR) with local search. This study uses generated retrieval pools. It measures selection quality separately from question answering.

### Reported question-answering results

Axyndra evaluated the packer with Qwen3-4B as the reader. The figures below come from the [v0.3.1 research summary](https://github.com/Axyndra-Research/axyndra-opt/blob/2dc826d91d45ca70de65c8ff64bbc735f925eeb2/README.md). Differences are in percentage points. The bundled synthetic benchmark does not reproduce these dataset runs.

| Dataset and embedding model | Evaluation | Reported difference |
| --- | --- | --- |
| HotpotQA · BGE-small-en-v1.5 | 800 questions, 220 and 380 tokens | +2.19 exact match vs greedy selection and +2.06 vs MMR with λ = 0.70 |
| MuSiQue · BGE-small-en-v1.5 | 400 questions, 260 tokens | +3.25 to +8.25 exact match across the tested baselines |
| HotpotQA · E5-small-v2 | 400 questions | +2.44 answer F1 vs MMR with λ = 0.70 |

At 900 tokens, the HotpotQA methods produced similar results. On longer multi-hop questions, retrieving the required passages did not always translate into correct answers.

## QOBLIB submissions

Axyndra submitted results for 395 instances to [ZIB-AOPT/QOBLIB](https://github.com/ZIB-AOPT/QOBLIB). On December 16, 2026, all three pull requests were open and their **Tests** and **Validate Submission** workflows had passed. The table summarizes Axyndra’s comparisons with the upstream main branch at submission time. Follow each pull request for its current status, evidence and competing submissions.

| Track | Instances | Reported comparison at submission | Reported optimality proofs |
| --- | ---: | --- | ---: |
| [Network #109](https://github.com/ZIB-AOPT/QOBLIB/pull/109) | 13 | 10 improvements and 3 ties across network11–23 | 0 |
| [Portfolio #110](https://github.com/ZIB-AOPT/QOBLIB/pull/110) | 192 | 128 previously open, 19 improvements and 45 ties | 24 |
| [Steiner #111](https://github.com/ZIB-AOPT/QOBLIB/pull/111) | 190 | 147 previously open, 2 improvements, 39 ties and 2 worse | 10 |

A previously open instance had no recorded reference value in that comparison. Automated checks verify submission requirements. Independent replication and a proof of global optimality each require additional evidence.

## Local MCP server

The installed `axyndra-opt-mcp` command serves JSON-RPC over standard input and output. Add this configuration to a compatible client with the command available on its path.

```json
{
  "mcpServers": {
    "axyndra-opt": {
      "command": "axyndra-opt-mcp"
    }
  }
}
```

The [server](axyndra_opt/mcp_server.py) exposes six tools — `detect_structure`, `solve_low_rank_qp`, `solve_ising_qubo`, `solve_network_qap`, `solve_steiner_packing` and `pack_rag_context`.

## Research and replication

- [QOBLIB experiments and solver design](https://doi.org/10.5281/zenodo.24985386) · Zenodo preprint
- [Phase diagrams, CorrTunnel-RG and Q-Neural experiments](https://doi.org/10.5281/zenodo.24985384) · Zenodo preprint
- [4L-RG Ising experiments](https://doi.org/10.5281/zenodo.24962918) · [Code archive](https://doi.org/10.5281/zenodo.24957788) · [Standalone Ising solver](https://github.com/Axyndra-Research/axyndra-rg-ising)
- [Manuscripts and PDFs](https://github.com/Axyndra-Research/axyndra-papers) · [Project Q-Genesis](https://axyndra-research.org/q-genesis/) · [Axyndra on X](https://x.com/axyndraresearch)

To [report a replication or discrepancy](https://github.com/Axyndra-Research/axyndra-opt/issues), include the package version or commit, hardware and software versions, command, seed, problem size and verifier output. For timing comparisons, include the number of runs and whether compilation and warmup were counted. For retrieval tests, report token budgets and answer quality alongside the optimization objective.
