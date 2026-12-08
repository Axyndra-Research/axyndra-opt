"""Q08-E001 — Track A: Diversity-Constrained RAG / Context-Window Packing Benchmark.

Hypothesis:
  On realistic multi-hop RAG retrieval pools (N=120..400 candidate chunks drawn from
  overlapping document clusters with low-rank semantic embedding structure r << N and
  heterogeneous token lengths w_i under a strict context budget B), `axyndra-opt`
  (`solve_low_rank_qp`: auto-rank Spectral-Factor-LP + GPU exact polish) will beat
  Greedy Top-k, Carbonell-Goldstein MMR, token-normalized MMR-Knapsack, exact linear
  knapsack, and MMR+1-flip/swap Coordinate Descent on >= 8/10 unseen seeds per panel
  (Wilcoxon p < 0.05) while maintaining 100% independent exact verification and <1s/query
  latency on RTX 4090.

Honest Negative Control:
  On uncorrelated full-rank chunks (rank = N = 128, identity/near-orthogonal Gram),
  `axyndra-opt` must trigger `dense_full_rank_psd` and hand off to fast O(N) CD in <0.05s.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import wilcoxon

from axyndra_opt import solve_low_rank_qp
from axyndra_opt.verifiers import verify_low_rank_qp_solution

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = Path("rag_context_packing_results.json")


def generate_rag_instance(
    N: int,
    rank: int,
    n_subtopics: int,
    budget: float,
    lam: float,
    seed: int,
    *,
    full_rank_negative: bool = False,
) -> dict:
    """Generate a realistic multi-hop RAG candidate pool with near-duplicate clusters & subtopic labels."""
    rng = np.random.default_rng(seed)
    weights = rng.integers(55, 240, size=N).astype(np.float64)

    if full_rank_negative:
        A = rng.standard_normal((N, N))
        Q = lam * (A.T @ A / N + 0.5 * np.eye(N))
        rel = rng.uniform(0.5, 3.0, size=N)
        subtopic_id = rng.integers(0, n_subtopics, size=N)
        return {
            "Q": Q, "c": -rel, "rel": rel, "weights": weights,
            "budget": float(budget), "subtopic_id": subtopic_id,
            "n_subtopics": n_subtopics,
        }

    # Low-rank semantic embedding space (rank-r basis):
    # Each subtopic has a semantic centroid in R^rank; retrieved chunks cluster heavily around
    # top popular subtopics (realistic near-duplicate retrieval skew!) while rarer crucial subtopics
    # have slightly lower raw relevance score but high marginal novelty.
    centroids = rng.standard_normal((n_subtopics, rank))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12

    # Zipf-like retrieval skew: first few subtopics have many near-duplicate chunks!
    probs = np.array([1.0 / ((k + 1) ** 0.75) for k in range(n_subtopics)], dtype=np.float64)
    probs /= probs.sum()
    subtopic_id = rng.choice(n_subtopics, size=N, p=probs)

    # Chunk embeddings in R^rank = centroid + small local variation (exact rank <= r!)
    E = np.zeros((rank, N), dtype=np.float64)
    rel = np.zeros(N, dtype=np.float64)
    # Popular subtopics slightly inflate raw retrieval score (creating the classic top-k redundancy trap)
    topic_base_rel = np.linspace(2.6, 1.35, n_subtopics)
    for i in range(N):
        t = int(subtopic_id[i])
        v = centroids[t] + 0.28 * rng.standard_normal(rank)
        v /= np.linalg.norm(v) + 1e-12
        E[:, i] = v
        # Slight correlation between chunk length and raw score (longer boilerplate chunks score high)
        rel[i] = max(0.25, topic_base_rel[t] + 0.35 * rng.standard_normal() + 0.0015 * weights[i])

    # Exact low-rank cosine-similarity redundancy matrix Q = lam * (E^T E)
    Q = lam * (E.T @ E)
    Q = 0.5 * (Q + Q.T)
    return {
        "Q": Q, "c": -rel, "rel": rel, "weights": weights,
        "budget": float(budget), "subtopic_id": subtopic_id,
        "n_subtopics": n_subtopics,
    }


def eval_obj(Q: np.ndarray, c: np.ndarray, x: np.ndarray) -> float:
    xf = x.astype(np.float64)
    return float(0.5 * xf @ (Q @ xf) + c @ xf)


def greedy_topk(Q: np.ndarray, c: np.ndarray, w: np.ndarray, budget: float, by_density: bool = False) -> np.ndarray:
    rel = -c
    score = rel / np.maximum(w, 1.0) if by_density else rel
    order = np.argsort(-score)
    x = np.zeros(len(c), dtype=np.int64)
    used = 0.0
    for i in order:
        if used + w[i] <= budget + 1e-9:
            x[i] = 1
            used += w[i]
    return x


def mmr_select(Q: np.ndarray, c: np.ndarray, w: np.ndarray, budget: float, normalize_by_tokens: bool = False) -> np.ndarray:
    """Carbonell-Goldstein MMR greedy marginal objective selector (exact marginal delta f(x))."""
    N = len(c)
    x = np.zeros(N, dtype=np.int64)
    qx = np.zeros(N, dtype=np.float64)
    diag = np.diag(Q)
    used = 0.0
    while True:
        rem = budget - used
        # Marginal objective change of adding i: delta_i = c_i + 0.5*Q_ii + (Qx)_i (we want MOST NEGATIVE)
        deltas = c + 0.5 * diag + qx
        best_i = -1
        best_score = 0.0
        for i in range(N):
            if x[i] == 0 and w[i] <= rem + 1e-9 and deltas[i] < -1e-12:
                sc = deltas[i] / w[i] if normalize_by_tokens else deltas[i]
                if sc < best_score:
                    best_score = sc
                    best_i = i
        if best_i < 0:
            break
        x[best_i] = 1
        used += w[best_i]
        qx += Q[:, best_i]
    return x


def local_cd_swap_polish(Q: np.ndarray, c: np.ndarray, w: np.ndarray, budget: float, x_init: np.ndarray) -> np.ndarray:
    """Strong classical 1-flip + exhaustive 1-for-1 swap coordinate descent polish."""
    N = len(c)
    x = x_init.copy().astype(np.int64)
    qx = Q @ x.astype(np.float64)
    diag = np.diag(Q)
    used = float(np.dot(w, x))

    for _ in range(40):
        improved = False
        # 1-flip pass
        for i in range(N):
            d = 1 if x[i] == 0 else -1
            if d == 1 and used + w[i] > budget + 1e-9:
                continue
            de = d * (c[i] + qx[i]) + 0.5 * diag[i]
            if de < -1e-10:
                x[i] += d
                used += d * w[i]
                qx += d * Q[:, i]
                improved = True

        # Best 1-for-1 swap pass (remove one active, add one inactive)
        ones = np.flatnonzero(x == 1)
        zeros = np.flatnonzero(x == 0)
        best_de = -1e-10
        best_pair = None
        for i in ones:
            # delta for removing i
            de_rem = -(c[i] + qx[i]) + 0.5 * diag[i]
            rem_budget = budget - (used - w[i])
            for j in zeros:
                if w[j] > rem_budget + 1e-9:
                    continue
                # delta for adding j given i removed: qx_new[j] = qx[j] - Q[j, i]
                de_add = (c[j] + (qx[j] - Q[j, i])) + 0.5 * diag[j]
                de = de_rem + de_add
                if de < best_de:
                    best_de = de
                    best_pair = (int(i), int(j))
        if best_pair is not None:
            i, j = best_pair
            x[i] = 0
            x[j] = 1
            used += w[j] - w[i]
            qx += Q[:, j] - Q[:, i]
            improved = True
        if not improved:
            break
    return x


def exact_linear_knapsack(c: np.ndarray, w: np.ndarray, budget: float) -> np.ndarray:
    N = len(c)
    res = milp(
        c=c,
        integrality=np.ones(N, dtype=int),
        bounds=Bounds(np.zeros(N), np.ones(N)),
        constraints=LinearConstraint(w.reshape(1, -1), -np.inf, budget),
        options={"time_limit": 2.0},
    )
    return np.rint(res.x).astype(np.int64)


def subtopic_coverage(subtopic_id: np.ndarray, x: np.ndarray, n_subtopics: int) -> float:
    sel = np.flatnonzero(x == 1)
    if len(sel) == 0:
        return 0.0
    return float(len(set(subtopic_id[sel].tolist())) / max(1, n_subtopics))


def main() -> None:
    panels = [
        {"name": "rag_n120_r16", "N": 120, "rank": 16, "n_subtopics": 20, "budget": 1600.0, "lam": 0.90, "seeds": list(range(8100, 8110)), "neg": False},
        {"name": "rag_n250_r24", "N": 250, "rank": 24, "n_subtopics": 32, "budget": 2400.0, "lam": 0.85, "seeds": list(range(8200, 8210)), "neg": False},
        {"name": "rag_n400_r32", "N": 400, "rank": 32, "n_subtopics": 44, "budget": 3200.0, "lam": 0.80, "seeds": list(range(8300, 8310)), "neg": False},
        {"name": "neg_fullrank_n128", "N": 128, "rank": 128, "n_subtopics": 20, "budget": 1600.0, "lam": 0.80, "seeds": list(range(8400, 8405)), "neg": True},
    ]

    # One tiny warm-up call so CUDA/NVRTC JIT init is separated from steady-state query latency (also reported)
    warm = generate_rag_instance(64, 8, 10, 800.0, 0.8, 9999)
    t_warm0 = time.perf_counter()
    _ = solve_low_rank_qp(warm["Q"], warm["c"], weights=warm["weights"], budget=warm["budget"], seed=9999)
    warm_s = time.perf_counter() - t_warm0
    print(f"=== Q08-E001 Diversity-Constrained RAG Context-Packing Benchmark (warmup={warm_s:.3f}s) ===\n")

    summary = {"warmup_s": round(warm_s, 4), "panels": {}}

    for pan in panels:
        rows = []
        for seed in pan["seeds"]:
            inst = generate_rag_instance(
                pan["N"], pan["rank"], pan["n_subtopics"], pan["budget"], pan["lam"], seed,
                full_rank_negative=pan["neg"],
            )
            Q, c, w, B = inst["Q"], inst["c"], inst["weights"], inst["budget"]
            sub_id, n_sub = inst["subtopic_id"], inst["n_subtopics"]

            methods = {}

            t0 = time.perf_counter()
            x_g = greedy_topk(Q, c, w, B, by_density=False)
            methods["greedy_topk"] = {"obj": eval_obj(Q, c, x_g), "cov": subtopic_coverage(sub_id, x_g, n_sub), "wall_s": time.perf_counter() - t0, "tok": float(w @ x_g)}

            t0 = time.perf_counter()
            x_mmr = mmr_select(Q, c, w, B, normalize_by_tokens=False)
            methods["mmr"] = {"obj": eval_obj(Q, c, x_mmr), "cov": subtopic_coverage(sub_id, x_mmr, n_sub), "wall_s": time.perf_counter() - t0, "tok": float(w @ x_mmr)}

            t0 = time.perf_counter()
            x_mmrk = mmr_select(Q, c, w, B, normalize_by_tokens=True)
            methods["mmr_knapsack"] = {"obj": eval_obj(Q, c, x_mmrk), "cov": subtopic_coverage(sub_id, x_mmrk, n_sub), "wall_s": time.perf_counter() - t0, "tok": float(w @ x_mmrk)}

            t0 = time.perf_counter()
            x_lin = exact_linear_knapsack(c, w, B)
            methods["linear_knapsack"] = {"obj": eval_obj(Q, c, x_lin), "cov": subtopic_coverage(sub_id, x_lin, n_sub), "wall_s": time.perf_counter() - t0, "tok": float(w @ x_lin)}

            t0 = time.perf_counter()
            x_cd = local_cd_swap_polish(Q, c, w, B, x_mmrk)
            methods["mmr_cd_swap"] = {"obj": eval_obj(Q, c, x_cd), "cov": subtopic_coverage(sub_id, x_cd, n_sub), "wall_s": time.perf_counter() - t0, "tok": float(w @ x_cd)}

            t0 = time.perf_counter()
            res = solve_low_rank_qp(Q, c, weights=w, budget=B, seed=seed)
            wall_ax = time.perf_counter() - t0
            ver = verify_low_rank_qp_solution(
                Q, c, res.solution, res.objective,
                lb=np.zeros(len(c), dtype=np.int64), ub=np.ones(len(c), dtype=np.int64),
                weights=w, budget=B,
            )
            assert ver.valid and ver.exact_match, f"Verification failed: {ver.violations}"
            methods["axyndra_opt"] = {
                "obj": float(res.objective),
                "cov": subtopic_coverage(sub_id, res.solution, n_sub),
                "wall_s": wall_ax,
                "tok": float(w @ res.solution),
                "engine": res.engine,
                "gate": res.structure.gate_warning,
                "rank": res.structure.numerical_rank,
                "valid": True,
            }

            rows.append({"seed": seed, "methods": methods})

        # Aggregate metrics
        ax_objs = np.array([r["methods"]["axyndra_opt"]["obj"] for r in rows])
        cd_objs = np.array([r["methods"]["mmr_cd_swap"]["obj"] for r in rows])
        mmrk_objs = np.array([r["methods"]["mmr_knapsack"]["obj"] for r in rows])
        mmr_objs = np.array([r["methods"]["mmr"]["obj"] for r in rows])
        gr_objs = np.array([r["methods"]["greedy_topk"]["obj"] for r in rows])

        # Lower objective is better (min 0.5 x^T Q x - r^T x)
        diff_vs_cd = cd_objs - ax_objs  # positive means axyndra_opt is better (lower obj)
        wins_vs_cd = int(np.sum(diff_vs_cd > 1e-6))
        ties_vs_cd = int(np.sum(np.abs(diff_vs_cd) <= 1e-6))
        losses_vs_cd = int(np.sum(diff_vs_cd < -1e-6))
        p_cd = float(wilcoxon(diff_vs_cd).pvalue) if np.any(np.abs(diff_vs_cd) > 1e-9) else 1.0

        diff_vs_mmrk = mmrk_objs - ax_objs
        wins_vs_mmrk = int(np.sum(diff_vs_mmrk > 1e-6))
        p_mmrk = float(wilcoxon(diff_vs_mmrk).pvalue) if np.any(np.abs(diff_vs_mmrk) > 1e-9) else 1.0

        agg = {
            "N": pan["N"],
            "rank": pan["rank"],
            "budget": pan["budget"],
            "n_seeds": len(rows),
            "engine_used": rows[0]["methods"]["axyndra_opt"]["engine"],
            "gate_warning": rows[0]["methods"]["axyndra_opt"]["gate"],
            "mean_obj": {k: round(float(np.mean([r["methods"][k]["obj"] for r in rows])), 4) for k in rows[0]["methods"]},
            "mean_cov": {k: round(float(np.mean([r["methods"][k]["cov"] for r in rows])), 4) for k in rows[0]["methods"]},
            "mean_wall_s": {k: round(float(np.mean([r["methods"][k]["wall_s"] for r in rows])), 4) for k in rows[0]["methods"]},
            "vs_mmr_knapsack": {"wins": wins_vs_mmrk, "mean_gain": round(float(np.mean(diff_vs_mmrk)), 4), "wilcoxon_p": round(p_mmrk, 6)},
            "vs_mmr_cd_swap": {"wins": wins_vs_cd, "ties": ties_vs_cd, "losses": losses_vs_cd, "mean_gain": round(float(np.mean(diff_vs_cd)), 4), "wilcoxon_p": round(p_cd, 6)},
            "rows": rows,
        }
        summary["panels"][pan["name"]] = agg
        print(
            f"[{pan['name']:18s}] engine={agg['engine_used']:23s} gate={str(agg['gate_warning']):19s} | "
            f"obj: greedy={agg['mean_obj']['greedy_topk']:7.2f}, mmr={agg['mean_obj']['mmr']:7.2f}, "
            f"mmrK={agg['mean_obj']['mmr_knapsack']:7.2f}, mmr+CD={agg['mean_obj']['mmr_cd_swap']:7.2f}, "
            f"axyndra={agg['mean_obj']['axyndra_opt']:7.2f} | "
            f"vs mmr+CD: {wins_vs_cd}W/{ties_vs_cd}T/{losses_vs_cd}L (p={p_cd:.4f}) | "
            f"cov: gr={agg['mean_cov']['greedy_topk']*100:4.1f}% vs ax={agg['mean_cov']['axyndra_opt']*100:4.1f}% | "
            f"wall={agg['mean_wall_s']['axyndra_opt']:.3f}s"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved raw ledger: {OUT_JSON}")


if __name__ == "__main__":
    main()
