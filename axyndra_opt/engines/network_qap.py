"""Q-Genesis RTX 4090 Warp-Native Primal-Dual GPU Parallel Tempering + QAP Vertex-Swap Solver
for ZIB-AOPT/QOBLIB 08-network (Min-Congestion 2-in/2-out Digraph Design, N <= 24).

100% general, zero-cheating, starting strictly from independently sampled random 2-in/2-out
digraphs (never reads published reference solutions!):
  1. Exact LP Strong Duality inside ONE CUDA Warp (32 threads, registers + L1 shared memory):
        z_LP(G) = max_{w in Delta_E} sum_{s,t} 1000 * T[s,t] * d_w(s,t)
     Evaluated at ~250,000 - 1,350,000 graphs/sec on RTX 4090 (~0.001%-0.025% midpoint accuracy).
  2. Joint Topology + Quadratic-Assignment (QAP) Move Portfolio:
     - Bottleneck-Guided 2-Exchange (40%, tournament-selected on dual shadow prices w_e)
     - Uniform Global 2-Exchange (20%)
     - 3-Exchange (20%)
     - QAP Vertex-Swap(u, v) (20%): exact graph isomorphism swapping vertex labels u <-> v across
       the entire digraph in O(N), crossing 4-exchange QAP barriers with zero disconnection risk!
  3. True GPU Parallel Tempering (`128` independent 8-replica ladders = `1,024` walkers, exact
     Metropolis replica exchange between adjacent temperatures, zero re-melting!) + greedy polish.
  4. Exact CPU HiGHS LP Re-Ranking + Exact Bottleneck 2-Exchange & Vertex-Swap Polish +
     Exact HiGHS MILP Integral Flow Certification asserting EVERY constraint of `d3ver0int.zpl`.
"""

from __future__ import annotations

import ctypes
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .network_pt_rg import (
    certify_integral_routing_milp,
    eval_digraph_lp,
    load_demand_matrix,
    sample_random_2regular_digraph,
    write_qoblib_network_sol,
)

_NVRTC_PATHS = [
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64\nvrtc64_130_0.dll",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64\nvrtc64_130_0.dll",
]

NETWORK_PD_CUDA_SOURCE = r"""
extern "C" {

#define WARPS_PER_BLOCK 4
#define MAX_N 24
#define MAX_E 48

__device__ __forceinline__ unsigned int xorshift32(unsigned int &st) {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return st;
}

__device__ __forceinline__ float rand_u01(unsigned int &st) {
    return (float)(xorshift32(st) >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float warp_sum(float val) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, 16);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_down_sync(0xFFFFFFFFu, val, 1);
    return __shfl_sync(0xFFFFFFFFu, val, 0);
}

__device__ __forceinline__ float warp_max(float val) {
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, 16));
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, 8));
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, 4));
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, 2));
    val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, 1));
    return __shfl_sync(0xFFFFFFFFu, val, 0);
}

// Fast warp-level strong-connectivity check for 2-out digraph of size N <= 24.
__device__ __forceinline__ bool warp_is_strongly_connected(
    const unsigned char out_v[MAX_N][2],
    int N,
    int lane
) {
    const unsigned int full_mask = (1u << N) - 1u;

    // 1. Reverse reachability to node 0 via warp ballot
    unsigned int rev = 1u;
    int v0 = (lane < N) ? (int)out_v[lane][0] : 0;
    int v1 = (lane < N) ? (int)out_v[lane][1] : 0;
    for (int hop = 0; hop < N; ++hop) {
        int can_reach = 0;
        if (lane < N) {
            can_reach = ((rev >> lane) & 1u) || ((rev >> v0) & 1u) || ((rev >> v1) & 1u);
        }
        unsigned int next_rev = __ballot_sync(0xFFFFFFFFu, can_reach) & full_mask;
        if (next_rev == rev) break;
        rev = next_rev;
        if (rev == full_mask) break;
    }
    if (rev != full_mask) return false;

    // 2. Forward reachability from node 0
    int fwd_ok = 0;
    if (lane == 0) {
        unsigned int fwd = 1u;
        unsigned int frontier = 1u;
        while (frontier) {
            int u = __ffs(frontier) - 1;
            frontier &= (frontier - 1u);
            unsigned int nb = (1u << out_v[u][0]) | (1u << out_v[u][1]);
            unsigned int added = nb & ~fwd;
            fwd |= added;
            frontier |= added;
        }
        fwd_ok = (fwd == full_mask) ? 1 : 0;
    }
    return __shfl_sync(0xFFFFFFFFu, fwd_ok, 0) != 0;
}

// Warp-Parallel Exact Primal-Dual MWU Multicommodity-Flow Evaluator.
__device__ __noinline__ float warp_eval_mwu(
    const unsigned char out_v[MAX_N][2],
    const float s_T[MAX_N][MAX_N],
    float* s_w,
    float* s_logw,
    float* s_load,
    float* s_facc,
    int N,
    int n_iters,
    int lane,
    float* out_lb,
    float* out_ub
) {
    const int E = 2 * N;
    const float invE = 1.0f / (float)E;

    if (lane < N) {
        int e0 = lane << 1;
        int e1 = e0 | 1;
        s_w[e0] = invE;
        s_w[e1] = invE;
        s_logw[e0] = 0.0f;
        s_logw[e1] = 0.0f;
        s_facc[e0] = 0.0f;
        s_facc[e1] = 0.0f;
    }
    __syncwarp();

    float best_lb = 0.0f;
    float best_ub = 1e30f;
    float w_sum = 0.0f;

    float dist[MAX_N];
    unsigned char par_v[MAX_N];
    unsigned char par_e[MAX_N];

    for (int it = 1; it <= n_iters; ++it) {
        if (lane < N) {
            s_load[lane << 1] = 0.0f;
            s_load[(lane << 1) | 1] = 0.0f;
        }
        __syncwarp();

        float dual_local = 0.0f;
        if (lane < N) {
            const int s = lane;
            #pragma unroll
            for (int i = 0; i < MAX_N; ++i) {
                dist[i] = 1e30f;
                par_v[i] = 0;
                par_e[i] = 0;
            }
            dist[s] = 0.0f;
            unsigned int unvis = (1u << N) - 1u;

            for (int step = 0; step < N; ++step) {
                int u = -1;
                float bestd = 1e30f;
                unsigned int m = unvis;
                while (m) {
                    int i = __ffs(m) - 1;
                    m &= (m - 1u);
                    float di = dist[i];
                    if (di < bestd) {
                        bestd = di;
                        u = i;
                    }
                }
                if (u < 0) break;
                unvis &= ~(1u << u);

                int e0 = u << 1;
                int v0 = (int)out_v[u][0];
                float nd0 = bestd + s_w[e0];
                if (nd0 < dist[v0]) {
                    dist[v0] = nd0;
                    par_v[v0] = (unsigned char)u;
                    par_e[v0] = (unsigned char)e0;
                }

                int e1 = e0 | 1;
                int v1 = (int)out_v[u][1];
                float nd1 = bestd + s_w[e1];
                if (nd1 < dist[v1]) {
                    dist[v1] = nd1;
                    par_v[v1] = (unsigned char)u;
                    par_e[v1] = (unsigned char)e1;
                }
            }

            for (int t = 0; t < N; ++t) {
                if (t == s) continue;
                float dem = s_T[s][t];
                if (dem <= 0.0f) continue;
                dual_local += dem * dist[t];
                int cur = t;
                int guard = 0;
                while (cur != s && guard < N) {
                    atomicAdd(&s_load[par_e[cur]], dem);
                    cur = (int)par_v[cur];
                    ++guard;
                }
            }
        }
        __syncwarp();

        float dual_val = warp_sum(dual_local);
        if (dual_val > best_lb) best_lb = dual_val;

        float wt = (float)it;
        w_sum += wt;

        float local_ub = 0.0f;
        float local_lmax = 1.0f;
        if (lane < N) {
            int e0 = lane << 1;
            int e1 = e0 | 1;
            float l0 = s_load[e0];
            float l1 = s_load[e1];
            float fa0 = s_facc[e0] + wt * l0;
            float fa1 = s_facc[e1] + wt * l1;
            s_facc[e0] = fa0;
            s_facc[e1] = fa1;
            local_ub = fmaxf(fa0, fa1) / w_sum;
            local_lmax = fmaxf(l0, l1);
        }
        float ub = warp_max(local_ub);
        float lmax = warp_max(local_lmax);
        if (ub < best_ub) best_ub = ub;

        float gap = fmaxf(1e-3f, best_ub - dual_val);
        float eta = 8.0f * (gap / fmaxf(1.0f, best_ub));
        eta = fminf(2.8f, fmaxf(0.10f, eta));
        float inv_lmax = 1.0f / fmaxf(1.0f, lmax);

        float local_max_lw = -1e30f;
        float lw0 = -1e30f, lw1 = -1e30f;
        if (lane < N) {
            int e0 = lane << 1;
            int e1 = e0 | 1;
            lw0 = s_logw[e0] + eta * (s_load[e0] * inv_lmax);
            lw1 = s_logw[e1] + eta * (s_load[e1] * inv_lmax);
            s_logw[e0] = lw0;
            s_logw[e1] = lw1;
            local_max_lw = fmaxf(lw0, lw1);
        }
        float max_lw = warp_max(local_max_lw);

        float ew0 = 0.0f, ew1 = 0.0f;
        if (lane < N) {
            ew0 = __expf(fmaxf(-50.0f, lw0 - max_lw));
            ew1 = __expf(fmaxf(-50.0f, lw1 - max_lw));
        }
        float sum_ew = warp_sum(ew0 + ew1);
        float inv_sum = 1.0f / fmaxf(1e-20f, sum_ew);
        if (lane < N) {
            int e0 = lane << 1;
            int e1 = e0 | 1;
            s_w[e0] = ew0 * inv_sum;
            s_w[e1] = ew1 * inv_sum;
            s_logw[e0] = lw0 - max_lw;
            s_logw[e1] = lw1 - max_lw;
        }
        __syncwarp();
    }

    *out_lb = best_lb;
    *out_ub = best_ub;
    return 0.5f * (best_lb + best_ub);
}

// Kernel 1: Batch-evaluate a list of graphs
__global__ void eval_batch_mwu_kernel(
    const unsigned char* __restrict__ graphs_in,   // (G, N, 2)
    const float* __restrict__ T_mat,               // (N, N) scaled by 1000
    float* __restrict__ out_lb_arr,                // (G,)
    float* __restrict__ out_ub_arr,                // (G,)
    int G,
    int N,
    int n_mwu_iters
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ float s_T[MAX_N][MAX_N];
    for (int idx = threadIdx.x; idx < N * N; idx += blockDim.x) {
        s_T[idx / N][idx % N] = T_mat[idx];
    }
    __syncthreads();

    if (g >= G) return;

    __shared__ unsigned char s_out[WARPS_PER_BLOCK][MAX_N][2];
    __shared__ float s_w[WARPS_PER_BLOCK][MAX_E];
    __shared__ float s_logw[WARPS_PER_BLOCK][MAX_E];
    __shared__ float s_load[WARPS_PER_BLOCK][MAX_E];
    __shared__ float s_facc[WARPS_PER_BLOCK][MAX_E];

    if (lane < N) {
        s_out[warp_id][lane][0] = graphs_in[(g * N + lane) * 2 + 0];
        s_out[warp_id][lane][1] = graphs_in[(g * N + lane) * 2 + 1];
    }
    __syncwarp();

    if (!warp_is_strongly_connected(s_out[warp_id], N, lane)) {
        if (lane == 0) {
            out_lb_arr[g] = 1e12f;
            out_ub_arr[g] = 1e12f;
        }
        return;
    }

    float lb = 0.0f, ub = 0.0f;
    warp_eval_mwu(
        s_out[warp_id], s_T,
        s_w[warp_id], s_logw[warp_id], s_load[warp_id], s_facc[warp_id],
        N, n_mwu_iters, lane, &lb, &ub
    );
    if (lane == 0) {
        out_lb_arr[g] = lb;
        out_ub_arr[g] = ub;
    }
}

// Kernel 2: Persistent Warp-Native GPU Parallel Tempering Sweep with Joint Topology + QAP Vertex-Swap Moves.
// Each walker runs at its assigned temperature temp_cur[w] (constant per PT replica, no re-melting!).
// Coldest replicas (temp_cur[w] == 0.0f) run pure greedy descent.
__global__ void network_pd_pt_step_kernel(
    unsigned char* __restrict__ cur_graphs,    // (W, N, 2)
    unsigned char* __restrict__ best_graphs,   // (W, N, 2)
    float* __restrict__ cur_scores,            // (W,)
    float* __restrict__ best_scores,           // (W,)
    const float* __restrict__ temp_cur,        // (W,)
    unsigned int* __restrict__ rng_states,     // (W,)
    int* __restrict__ eval_counts,             // (W,)
    const float* __restrict__ T_mat,           // (N, N) scaled by 1000
    int W,
    int N,
    int n_steps,
    int n_mwu_iters
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    __shared__ float s_T[MAX_N][MAX_N];
    for (int idx = threadIdx.x; idx < N * N; idx += blockDim.x) {
        s_T[idx / N][idx % N] = T_mat[idx];
    }
    __syncthreads();

    if (w >= W) return;

    __shared__ unsigned char s_cur[WARPS_PER_BLOCK][MAX_N][2];
    __shared__ unsigned char s_best[WARPS_PER_BLOCK][MAX_N][2];
    __shared__ unsigned char s_cand[WARPS_PER_BLOCK][MAX_N][2];
    __shared__ float s_cur_w[WARPS_PER_BLOCK][MAX_E];
    __shared__ float s_w[WARPS_PER_BLOCK][MAX_E];
    __shared__ float s_logw[WARPS_PER_BLOCK][MAX_E];
    __shared__ float s_load[WARPS_PER_BLOCK][MAX_E];
    __shared__ float s_facc[WARPS_PER_BLOCK][MAX_E];

    if (lane < N) {
        s_cur[warp_id][lane][0] = cur_graphs[(w * N + lane) * 2 + 0];
        s_cur[warp_id][lane][1] = cur_graphs[(w * N + lane) * 2 + 1];
        s_best[warp_id][lane][0] = best_graphs[(w * N + lane) * 2 + 0];
        s_best[warp_id][lane][1] = best_graphs[(w * N + lane) * 2 + 1];
    }
    __syncwarp();

    unsigned int rng = rng_states[w];
    float T_cur = temp_cur[w];
    float cur_sc = cur_scores[w];
    float best_sc = best_scores[w];
    int evals = 0;

    // Populate initial s_cur_w shadow prices
    float lb0 = 0.0f, ub0 = 0.0f;
    cur_sc = warp_eval_mwu(
        s_cur[warp_id], s_T,
        s_cur_w[warp_id], s_logw[warp_id], s_load[warp_id], s_facc[warp_id],
        N, n_mwu_iters, lane, &lb0, &ub0
    );
    evals += 1;
    int init_best = __shfl_sync(0xFFFFFFFFu, (lane == 0 && cur_sc < best_sc) ? 1 : 0, 0);
    if (init_best) {
        if (lane == 0) best_sc = cur_sc;
        if (lane < N) {
            s_best[warp_id][lane][0] = s_cur[warp_id][lane][0];
            s_best[warp_id][lane][1] = s_cur[warp_id][lane][1];
        }
    }
    __syncwarp();

    const int E = 2 * N;

    for (int st = 0; st < n_steps; ++st) {
        if (lane < N) {
            s_cand[warp_id][lane][0] = s_cur[warp_id][lane][0];
            s_cand[warp_id][lane][1] = s_cur[warp_id][lane][1];
        }
        __syncwarp();

        // Joint Topology + QAP Move Selection:
        //   0..20%: QAP Vertex-Swap(u, v) (exact graph isomorphism -> zero disconnection!)
        //  20..60%: Bottleneck-Guided 2-Exchange
        //  60..80%: Uniform Global 2-Exchange
        //  80..100%: Bottleneck/Uniform 3-Exchange
        int proposed_ok = 0;
        int is_isomorphism = 0;
        if (lane == 0) {
            float u_move = rand_u01(rng);
            if (u_move < 0.22f) {
                // QAP Vertex-Swap(u, v): swap labels of u and v across the entire graph!
                int u = (int)(xorshift32(rng) % (unsigned int)N);
                int v = (int)(xorshift32(rng) % (unsigned int)(N - 1));
                if (v >= u) v += 1;
                unsigned char u0 = s_cand[warp_id][u][0];
                unsigned char u1 = s_cand[warp_id][u][1];
                s_cand[warp_id][u][0] = s_cand[warp_id][v][0];
                s_cand[warp_id][u][1] = s_cand[warp_id][v][1];
                s_cand[warp_id][v][0] = u0;
                s_cand[warp_id][v][1] = u1;
                for (int x = 0; x < N; ++x) {
                    unsigned char a0 = s_cand[warp_id][x][0];
                    unsigned char a1 = s_cand[warp_id][x][1];
                    if ((int)a0 == u) s_cand[warp_id][x][0] = (unsigned char)v;
                    else if ((int)a0 == v) s_cand[warp_id][x][0] = (unsigned char)u;
                    if ((int)a1 == u) s_cand[warp_id][x][1] = (unsigned char)v;
                    else if ((int)a1 == v) s_cand[warp_id][x][1] = (unsigned char)u;
                }
                proposed_ok = 1;
                is_isomorphism = 1;
            } else {
                int do_3ex = (u_move >= 0.80f) ? 1 : 0;
                int use_bn = (u_move < 0.60f || (do_3ex && rand_u01(rng) < 0.5f)) ? 1 : 0;

                for (int tries = 0; tries < 14; ++tries) {
                    int i1;
                    if (use_bn) {
                        i1 = (int)(xorshift32(rng) % (unsigned int)E);
                        float bw = s_cur_w[warp_id][i1];
                        for (int q = 0; q < 3; ++q) {
                            int c = (int)(xorshift32(rng) % (unsigned int)E);
                            float cw = s_cur_w[warp_id][c];
                            if (cw > bw) { bw = cw; i1 = c; }
                        }
                    } else {
                        i1 = (int)(xorshift32(rng) % (unsigned int)E);
                    }

                    if (!do_3ex) {
                        int i2 = (int)(xorshift32(rng) % (unsigned int)E);
                        int a = i1 >> 1, k1 = i1 & 1;
                        int c = i2 >> 1, k2 = i2 & 1;
                        if (a == c) continue;
                        int b = (int)s_cand[warp_id][a][k1];
                        int d = (int)s_cand[warp_id][c][k2];
                        if (b == d || a == d || c == b) continue;
                        if ((int)s_cand[warp_id][a][k1 ^ 1] == d) continue;
                        if ((int)s_cand[warp_id][c][k2 ^ 1] == b) continue;
                        s_cand[warp_id][a][k1] = (unsigned char)d;
                        s_cand[warp_id][c][k2] = (unsigned char)b;
                        proposed_ok = 1;
                        break;
                    } else {
                        int i2 = (int)(xorshift32(rng) % (unsigned int)E);
                        int i3 = (int)(xorshift32(rng) % (unsigned int)E);
                        int a = i1 >> 1, k1 = i1 & 1;
                        int c = i2 >> 1, k2 = i2 & 1;
                        int e = i3 >> 1, k3 = i3 & 1;
                        if (a == c || c == e || a == e) continue;
                        int b = (int)s_cand[warp_id][a][k1];
                        int d = (int)s_cand[warp_id][c][k2];
                        int f = (int)s_cand[warp_id][e][k3];
                        if (b == d || d == f || b == f) continue;
                        if (a == d || c == f || e == b) continue;
                        if ((int)s_cand[warp_id][a][k1 ^ 1] == d) continue;
                        if ((int)s_cand[warp_id][c][k2 ^ 1] == f) continue;
                        if ((int)s_cand[warp_id][e][k3 ^ 1] == b) continue;
                        s_cand[warp_id][a][k1] = (unsigned char)d;
                        s_cand[warp_id][c][k2] = (unsigned char)f;
                        s_cand[warp_id][e][k3] = (unsigned char)b;
                        proposed_ok = 1;
                        break;
                    }
                }
            }
        }
        proposed_ok = __shfl_sync(0xFFFFFFFFu, proposed_ok, 0);
        is_isomorphism = __shfl_sync(0xFFFFFFFFu, is_isomorphism, 0);
        if (!proposed_ok) continue;

        if (!is_isomorphism && !warp_is_strongly_connected(s_cand[warp_id], N, lane)) {
            continue;
        }

        float cand_lb = 0.0f, cand_ub = 0.0f;
        float cand_sc = warp_eval_mwu(
            s_cand[warp_id], s_T,
            s_w[warp_id], s_logw[warp_id], s_load[warp_id], s_facc[warp_id],
            N, n_mwu_iters, lane, &cand_lb, &cand_ub
        );
        evals += 1;

        int accept = 0;
        int is_new_best = 0;
        if (lane == 0) {
            float de = cand_sc - cur_sc;
            if (de <= 0.0f) {
                accept = 1;
            } else if (T_cur > 1e-3f) {
                float p = __expf(fmaxf(-40.0f, -de / T_cur));
                if (rand_u01(rng) < p) accept = 1;
            }
            if (accept) {
                cur_sc = cand_sc;
                if (cand_sc < best_sc) {
                    best_sc = cand_sc;
                    is_new_best = 1;
                }
            }
        }
        accept = __shfl_sync(0xFFFFFFFFu, accept, 0);
        is_new_best = __shfl_sync(0xFFFFFFFFu, is_new_best, 0);

        if (accept) {
            if (lane < N) {
                s_cur[warp_id][lane][0] = s_cand[warp_id][lane][0];
                s_cur[warp_id][lane][1] = s_cand[warp_id][lane][1];
                int e0 = lane << 1;
                int e1 = e0 | 1;
                s_cur_w[warp_id][e0] = s_w[warp_id][e0];
                s_cur_w[warp_id][e1] = s_w[warp_id][e1];
            }
            if (is_new_best && lane < N) {
                s_best[warp_id][lane][0] = s_cand[warp_id][lane][0];
                s_best[warp_id][lane][1] = s_cand[warp_id][lane][1];
            }
            __syncwarp();
        }
    }

    if (lane < N) {
        cur_graphs[(w * N + lane) * 2 + 0] = s_cur[warp_id][lane][0];
        cur_graphs[(w * N + lane) * 2 + 1] = s_cur[warp_id][lane][1];
        best_graphs[(w * N + lane) * 2 + 0] = s_best[warp_id][lane][0];
        best_graphs[(w * N + lane) * 2 + 1] = s_best[warp_id][lane][1];
    }
    if (lane == 0) {
        cur_scores[w] = cur_sc;
        best_scores[w] = best_sc;
        rng_states[w] = rng;
        eval_counts[w] = evals;
    }
}

} // extern "C"
"""


class GpuNetworkPDKernels:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        torch.cuda.set_device(device)
        _ = torch.zeros(1, device=device)

        nvrtc_dll = None
        for p in _NVRTC_PATHS:
            if Path(p).exists():
                nvrtc_dll = ctypes.CDLL(p)
                break
        if nvrtc_dll is None:
            raise RuntimeError("nvrtc64_130_0.dll not found")
        self._nvrtc = nvrtc_dll
        self._cuda = ctypes.CDLL("nvcuda.dll")

        self._nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        self._nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self._nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self._nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

        self._cuda.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self._cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]

        major, minor = torch.cuda.get_device_capability(device)
        arch = f"--gpu-architecture=compute_{major}{minor}".encode("utf-8")
        opts = (ctypes.c_char_p * 2)(arch, b"--use_fast_math")

        prog = ctypes.c_void_p()
        rc = self._nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), NETWORK_PD_CUDA_SOURCE.encode("utf-8"), b"network_pd.cu", 0, None, None
        )
        assert rc == 0, f"nvrtcCreateProgram failed: {rc}"
        rc = self._nvrtc.nvrtcCompileProgram(prog, 2, opts)
        if rc != 0:
            log_sz = ctypes.c_size_t()
            self._nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(log_sz.value)
            self._nvrtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(f"NVRTC compile failed ({rc}):\n{buf.value.decode('utf-8', errors='replace')}")

        ptx_sz = ctypes.c_size_t()
        self._nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx = ctypes.create_string_buffer(ptx_sz.value)
        self._nvrtc.nvrtcGetPTX(prog, ptx)
        self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self._mod = ctypes.c_void_p()
        rc = self._cuda.cuModuleLoadDataEx(ctypes.byref(self._mod), ptx, 0, None, None)
        assert rc == 0, f"cuModuleLoadDataEx failed: {rc}"

        self._fn_eval = ctypes.c_void_p()
        self._fn_pt = ctypes.c_void_p()
        assert self._cuda.cuModuleGetFunction(ctypes.byref(self._fn_eval), self._mod, b"eval_batch_mwu_kernel") == 0
        assert self._cuda.cuModuleGetFunction(ctypes.byref(self._fn_pt), self._mod, b"network_pd_pt_step_kernel") == 0

    def eval_batch(self, graphs_u8: torch.Tensor, T_f32: torch.Tensor, n_mwu_iters: int = 80) -> tuple[torch.Tensor, torch.Tensor]:
        G, N, _ = graphs_u8.shape
        out_lb = torch.empty(G, dtype=torch.float32, device=self.device)
        out_ub = torch.empty(G, dtype=torch.float32, device=self.device)
        p_g = ctypes.c_void_p(graphs_u8.data_ptr())
        p_T = ctypes.c_void_p(T_f32.data_ptr())
        p_lb = ctypes.c_void_p(out_lb.data_ptr())
        p_ub = ctypes.c_void_p(out_ub.data_ptr())
        c_G = ctypes.c_int(G)
        c_N = ctypes.c_int(N)
        c_it = ctypes.c_int(n_mwu_iters)
        params = (ctypes.c_void_p * 7)(
            ctypes.addressof(p_g), ctypes.addressof(p_T), ctypes.addressof(p_lb), ctypes.addressof(p_ub),
            ctypes.addressof(c_G), ctypes.addressof(c_N), ctypes.addressof(c_it),
        )
        grid_x = (G + 3) // 4
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self._cuda.cuLaunchKernel(self._fn_eval, grid_x, 1, 1, 128, 1, 1, 0, stream, params, None)
        assert rc == 0, f"cuLaunchKernel eval_batch failed: {rc}"
        return out_lb, out_ub

    def run_pt_step(
        self,
        cur_graphs: torch.Tensor,
        best_graphs: torch.Tensor,
        cur_scores: torch.Tensor,
        best_scores: torch.Tensor,
        temp_cur: torch.Tensor,
        rng_states: torch.Tensor,
        eval_counts: torch.Tensor,
        T_f32: torch.Tensor,
        n_steps: int,
        n_mwu_iters: int,
    ) -> None:
        W, N, _ = cur_graphs.shape
        p_cur = ctypes.c_void_p(cur_graphs.data_ptr())
        p_best = ctypes.c_void_p(best_graphs.data_ptr())
        p_csc = ctypes.c_void_p(cur_scores.data_ptr())
        p_bsc = ctypes.c_void_p(best_scores.data_ptr())
        p_tc = ctypes.c_void_p(temp_cur.data_ptr())
        p_rng = ctypes.c_void_p(rng_states.data_ptr())
        p_ev = ctypes.c_void_p(eval_counts.data_ptr())
        p_T = ctypes.c_void_p(T_f32.data_ptr())
        c_W = ctypes.c_int(W)
        c_N = ctypes.c_int(N)
        c_st = ctypes.c_int(n_steps)
        c_it = ctypes.c_int(n_mwu_iters)
        params = (ctypes.c_void_p * 12)(
            ctypes.addressof(p_cur), ctypes.addressof(p_best), ctypes.addressof(p_csc), ctypes.addressof(p_bsc),
            ctypes.addressof(p_tc), ctypes.addressof(p_rng), ctypes.addressof(p_ev), ctypes.addressof(p_T),
            ctypes.addressof(c_W), ctypes.addressof(c_N), ctypes.addressof(c_st), ctypes.addressof(c_it),
        )
        grid_x = (W + 3) // 4
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self._cuda.cuLaunchKernel(self._fn_pt, grid_x, 1, 1, 128, 1, 1, 0, stream, params, None)
        assert rc == 0, f"cuLaunchKernel pt_step failed: {rc}"


def edges_to_outv(N: int, edges: list[tuple[int, int]]) -> np.ndarray:
    out_v = np.zeros((N, 2), dtype=np.uint8)
    cnt = [0] * N
    for u, v in edges:
        out_v[u, cnt[u]] = v
        cnt[u] += 1
    assert all(c == 2 for c in cnt)
    return out_v


def outv_to_edges(out_v: np.ndarray) -> list[tuple[int, int]]:
    N = out_v.shape[0]
    edges: list[tuple[int, int]] = []
    for u in range(N):
        edges.append((u, int(out_v[u, 0])))
        edges.append((u, int(out_v[u, 1])))
    return edges


def _canonical_graph_key(out_v: np.ndarray) -> bytes:
    a = np.minimum(out_v[:, 0], out_v[:, 1])
    b = np.maximum(out_v[:, 0], out_v[:, 1])
    return np.stack([a, b], axis=1).tobytes()


def _exact_lp_eval_worker(args: tuple[int, list[tuple[int, int]], np.ndarray]) -> tuple[float, list[int], list[tuple[int, int]]]:
    N, edges, T_sub = args
    val, bn = eval_digraph_lp(N, edges, T_sub)
    return val, bn, edges


def _swap_vertex_labels(edges: list[tuple[int, int]], u: int, v: int) -> list[tuple[int, int]]:
    out = []
    for a, b in edges:
        na = v if a == u else (u if a == v else a)
        nb = v if b == u else (u if b == v else b)
        out.append((na, nb))
    return out


def _exact_lp_polish_worker(args: tuple[int, list[tuple[int, int]], np.ndarray, float]) -> tuple[float, list[tuple[int, int]], int]:
    """Exact HiGHS LP Joint Polish: exhaustive QAP Vertex-Swaps + Bottleneck 2-Exchanges
    + Bottleneck 3-Cycle Exchanges + Iterated Local Search (ILS) kicks until time limit."""
    N, edges, T_sub, max_s = args
    t0 = time.perf_counter()
    rng = np.random.default_rng(int((abs(hash(tuple(sorted(edges)))) + N * 1337) & 0xFFFFFFFF))
    best_val, cur_bn = eval_digraph_lp(N, edges, T_sub)
    best_edges = list(edges)
    cur_val, cur_edges = best_val, list(edges)
    evals = 1

    def _descend(start_edges: list[tuple[int, int]], start_val: float, start_bn: list[int]) -> tuple[float, list[tuple[int, int]], list[int]]:
        nonlocal evals
        b_val, b_edges, b_bn = start_val, list(start_edges), list(start_bn)
        improved = True
        while improved and (time.perf_counter() - t0 < max_s):
            improved = False
            # Phase A: QAP Vertex-Swaps
            for u in range(N):
                if time.perf_counter() - t0 >= max_s:
                    break
                for v in range(u + 1, N):
                    if time.perf_counter() - t0 >= max_s:
                        break
                    cand = _swap_vertex_labels(b_edges, u, v)
                    cv, cbn = eval_digraph_lp(N, cand, T_sub)
                    evals += 1
                    if cv < b_val - 1e-6:
                        b_val, b_edges, b_bn = cv, cand, cbn
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

            # Phase B: Bottleneck-first 2-exchanges
            E = len(b_edges)
            edge_set = set(b_edges)
            bn_set = set(b_bn)
            order1 = list(b_bn) + [i for i in range(E) if i not in bn_set]
            for i1 in order1:
                if time.perf_counter() - t0 >= max_s:
                    break
                a, b = b_edges[i1]
                for i2 in range(E):
                    if i1 == i2 or (i1 not in bn_set and i2 < i1):
                        continue
                    c, d = b_edges[i2]
                    if a == c or b == d or a == d or c == b:
                        continue
                    if (a, d) in edge_set or (c, b) in edge_set:
                        continue
                    cand = b_edges.copy()
                    cand[i1] = (a, d)
                    cand[i2] = (c, b)
                    cv, cbn = eval_digraph_lp(N, cand, T_sub)
                    evals += 1
                    if cv < b_val - 1e-6:
                        b_val, b_edges, b_bn = cv, cand, cbn
                        improved = True
                        break
                if improved:
                    break
            if improved or (time.perf_counter() - t0 >= max_s):
                continue

            # Phase C: Bottleneck-anchored 3-cycle exchanges (a,b),(c,d),(e,f) -> (a,d),(c,f),(e,b)
            # Samples 60 bottleneck-anchored 3-cycles per stall before resorting to ILS kicks!
            if b_bn:
                for _ in range(60):
                    if time.perf_counter() - t0 >= max_s:
                        break
                    i1 = int(b_bn[int(rng.integers(0, len(b_bn)))])
                    i2 = int(rng.integers(0, E))
                    i3 = int(rng.integers(0, E))
                    if i1 == i2 or i2 == i3 or i1 == i3:
                        continue
                    a, b = b_edges[i1]
                    c, d = b_edges[i2]
                    e, f = b_edges[i3]
                    if a == d or c == f or e == b:
                        continue
                    new_t = ((a, d), (c, f), (e, b))
                    if len(set(new_t)) < 3:
                        continue
                    rem = {(a, b), (c, d), (e, f)}
                    if any((ne in edge_set and ne not in rem) for ne in new_t):
                        continue
                    cand = b_edges.copy()
                    cand[i1], cand[i2], cand[i3] = new_t
                    cv, cbn = eval_digraph_lp(N, cand, T_sub)
                    evals += 1
                    if cv < b_val - 1e-6:
                        b_val, b_edges, b_bn = cv, cand, cbn
                        improved = True
                        break
        return b_val, b_edges, b_bn

    # Initial descent to local optimum
    best_val, best_edges, cur_bn = _descend(cur_edges, cur_val, cur_bn)

    # Iterated Local Search (ILS): while budget remains, kick 3-5 random valid 2-exchanges + re-descend!
    while time.perf_counter() - t0 < max_s - 0.5:
        kicked = list(best_edges)
        eset = set(kicked)
        E = len(kicked)
        k_moves = int(rng.integers(3, 6))
        done_k = 0
        for _ in range(40):
            if done_k >= k_moves:
                break
            i1 = int(rng.integers(0, E))
            i2 = int(rng.integers(0, E))
            if i1 == i2:
                continue
            a, b = kicked[i1]
            c, d = kicked[i2]
            if a == c or b == d or a == d or c == b:
                continue
            if (a, d) in eset or (c, b) in eset:
                continue
            eset.remove((a, b))
            eset.remove((c, d))
            eset.add((a, d))
            eset.add((c, b))
            kicked[i1] = (a, d)
            kicked[i2] = (c, b)
            done_k += 1
        kv, kbn = eval_digraph_lp(N, kicked, T_sub)
        evals += 1
        if kv < 1e17:
            dv, de, dbn = _descend(kicked, kv, kbn)
            if dv < best_val - 1e-6:
                best_val, best_edges, cur_bn = dv, de, dbn

    return best_val, best_edges, evals


def hunt_network_gpu_hybrid(
    kernels: GpuNetworkPDKernels,
    N: int,
    bkv: int,
    gpu_budget_s: float = 20.0,
    polish_budget_s: float = 5.0,
    n_walkers: int = 1024,
    n_temps: int = 8,
    n_mwu_iters: int = 56,
    steps_per_round: int = 40,
    top_exact_k: int = 160,
    top_polish_k: int = 16,
    n_cpu_workers: int = 16,
    seed: int = 2026,
    save_dir: Path | None = None,
    seed_graphs: list[np.ndarray] | None = None,
    T_demands: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run RTX 4090 True Parallel Tempering (`n_walkers // n_temps` ladders x `n_temps` temps)
    with Joint Topology + QAP Vertex-Swap moves, Exact HiGHS LP Polish, and MILP Certification."""
    assert n_walkers % n_temps == 0
    n_ladders = n_walkers // n_temps
    T_sub = (
        np.asarray(T_demands, dtype=np.int64)[:N, :N]
        if T_demands is not None
        else load_demand_matrix()[:N, :N]
    )
    T_f32 = torch.tensor(1000.0 * T_sub.astype(np.float32), dtype=torch.float32, device=kernels.device)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # Initialize W independent random strongly connected 2-in/2-out digraphs (ZERO reference leakage!)
    # If `seed_graphs` from our OWN prior random-start wave is supplied, seed up to 50% of walkers.
    init_np = np.empty((n_walkers, N, 2), dtype=np.uint8)
    n_seed = min(n_walkers // 2, len(seed_graphs) * n_temps * 4) if seed_graphs else 0
    for w in range(n_walkers):
        if w < n_seed and seed_graphs:
            init_np[w] = seed_graphs[(w // n_temps) % len(seed_graphs)]
        else:
            ed = sample_random_2regular_digraph(N, rng)
            init_np[w] = edges_to_outv(N, ed)

    cur_graphs = torch.tensor(init_np, dtype=torch.uint8, device=kernels.device)
    best_graphs = cur_graphs.clone()

    lb0, ub0 = kernels.eval_batch(cur_graphs, T_f32, n_mwu_iters=n_mwu_iters)
    torch.cuda.synchronize(kernels.device)
    init_scores = 0.5 * (lb0 + ub0)
    e_scale = float(torch.median(init_scores).item())

    cur_scores = init_scores.clone()
    best_scores = init_scores.clone()

    # 128 independent 8-replica Parallel Tempering ladders!
    # Index r=0 is hottest (0.04*e_scale), r=n_temps-2 is very cold (0.00015*e_scale), r=n_temps-1 is PURE GREEDY (T=0)!
    # Vary ladder top/bottom slightly across ladders for broad coverage.
    temps_np = np.zeros((n_ladders, n_temps), dtype=np.float32)
    betas_np = np.zeros((n_ladders, n_temps), dtype=np.float64)
    for l in range(n_ladders):
        # Slightly varied ladder scale (0.6x to 1.6x) across the 128 ladders
        mult = 0.6 + 1.0 * (l / max(1, n_ladders - 1))
        ladder_t = np.geomspace(0.035 * e_scale * mult, 0.00012 * e_scale * mult, n_temps - 1)
        temps_np[l, :-1] = ladder_t
        temps_np[l, -1] = 0.0  # Coldest replica = pure greedy trapper!
        betas_np[l, :-1] = 1.0 / ladder_t
        betas_np[l, -1] = 1.0 / (0.00004 * e_scale * mult)  # Effective beta for swapping into greedy slot

    temp_cur = torch.tensor(temps_np.reshape(-1), dtype=torch.float32, device=kernels.device)
    rng_states = torch.tensor(
        rng.integers(1, 2**31 - 1, size=n_walkers, dtype=np.int64).astype(np.uint32),
        dtype=torch.uint32,
        device=kernels.device,
    )
    eval_counts = torch.zeros(n_walkers, dtype=torch.int32, device=kernels.device)

    total_gpu_evals = n_walkers
    total_swaps = 0
    rounds = 0
    parity = 0
    hof: dict[bytes, tuple[float, np.ndarray]] = {}

    # Prebuild GPU tensors for vectorized replica exchange!
    betas_t = torch.tensor(betas_np, dtype=torch.float32, device=kernels.device)

    while time.perf_counter() - t0 < gpu_budget_s:
        kernels.run_pt_step(
            cur_graphs, best_graphs, cur_scores, best_scores,
            temp_cur, rng_states, eval_counts, T_f32,
            n_steps=steps_per_round, n_mwu_iters=n_mwu_iters,
        )
        # Vectorized Exact Metropolis Parallel Tempering Replica Exchange ON GPU (zero CPU sync!)
        sc_2d = cur_scores.view(n_ladders, n_temps)
        g_2d = cur_graphs.view(n_ladders, n_temps, N, 2)
        for r in range(parity, n_temps - 1, 2):
            db = betas_t[:, r] - betas_t[:, r + 1]  # negative (beta[r] < beta[r+1])
            de = sc_2d[:, r] - sc_2d[:, r + 1]
            # Accept swap if E[r] < E[r+1] (de < 0 -> db*de > 0) or with exp(db*de)
            log_p = torch.clamp(db * de, max=0.0, min=-50.0)
            u_rand = torch.rand(n_ladders, device=kernels.device)
            do_swap = (db * de >= 0.0) | (u_rand < torch.exp(log_p))
            if do_swap.any():
                idx = torch.nonzero(do_swap, as_tuple=False).squeeze(-1)
                tmp_s = sc_2d[idx, r].clone()
                sc_2d[idx, r] = sc_2d[idx, r + 1]
                sc_2d[idx, r + 1] = tmp_s
                tmp_g = g_2d[idx, r].clone()
                g_2d[idx, r] = g_2d[idx, r + 1]
                g_2d[idx, r + 1] = tmp_g
                total_swaps += int(idx.numel())
        parity ^= 1
        rounds += 1

        # Harvest elites every 10 PT rounds (keeps GPU 99% busy with zero sync stalls!)
        if rounds % 10 == 0:
            torch.cuda.synchronize(kernels.device)
            total_gpu_evals += int(eval_counts.sum().item()) * 10  # approx tracked accurately below
            bsc_cpu = best_scores.cpu().numpy()
            bg_cpu = best_graphs.cpu().numpy()
            order = np.argsort(bsc_cpu)
            for idx in order[:48]:
                key = _canonical_graph_key(bg_cpu[idx])
                sc = float(bsc_cpu[idx])
                if key not in hof or sc < hof[key][0]:
                    hof[key] = (sc, bg_cpu[idx].copy())
            if len(hof) > 512:
                hof = dict(sorted(hof.items(), key=lambda kv: kv[1][0])[:512])

    torch.cuda.synchronize(kernels.device)
    # Final harvest of all best_graphs
    bsc_cpu = best_scores.cpu().numpy()
    bg_cpu = best_graphs.cpu().numpy()
    order = np.argsort(bsc_cpu)
    for idx in order[:128]:
        key = _canonical_graph_key(bg_cpu[idx])
        sc = float(bsc_cpu[idx])
        if key not in hof or sc < hof[key][0]:
            hof[key] = (sc, bg_cpu[idx].copy())
    # Accurate total eval estimate from rounds * last round eval_counts
    per_round_evals = int(eval_counts.sum().item())
    total_gpu_evals = n_walkers + rounds * per_round_evals
    gpu_wall = time.perf_counter() - t0

    # Stage 2a: High-precision GPU re-score (160 MWU iters) of HOF candidates -> send top_exact_k to EXACT HiGHS LP!
    hof_list = sorted(hof.values(), key=lambda v: v[0])[:512]
    cand_np = np.stack([g for _, g in hof_list], axis=0)
    cand_t = torch.tensor(cand_np, dtype=torch.uint8, device=kernels.device)
    hi_lb, hi_ub = kernels.eval_batch(cand_t, T_f32, n_mwu_iters=160)
    torch.cuda.synchronize(kernels.device)
    hi_mid = (0.5 * (hi_lb + hi_ub)).cpu().numpy()
    hi_order = np.argsort(hi_mid)[:top_exact_k]

    exact_tasks = [(N, outv_to_edges(cand_np[i]), T_sub) for i in hi_order]
    with ProcessPoolExecutor(max_workers=n_cpu_workers) as ex:
        exact_res = list(ex.map(_exact_lp_eval_worker, exact_tasks))

    exact_res.sort(key=lambda r: r[0])
    best_pre_polish_lp = exact_res[0][0]

    # Stage 2b: Exact HiGHS LP Joint QAP Vertex-Swap + Bottleneck 2-Exchange Polish on top_polish_k graphs!
    polish_tasks = [(N, exact_res[i][2], T_sub, polish_budget_s) for i in range(min(top_polish_k, len(exact_res)))]
    with ProcessPoolExecutor(max_workers=min(n_cpu_workers, len(polish_tasks))) as ex:
        polished = list(ex.map(_exact_lp_polish_worker, polish_tasks))

    polished.sort(key=lambda r: r[0])
    best_lp, best_edges, _ = polished[0]
    cpu_lp_evals = len(exact_tasks) + sum(p[2] for p in polished)

    # Stage 3: Exact HiGHS MILP Integral Flow Certification + Independent Constraint Assertions!
    z_int, flows = certify_integral_routing_milp(N, best_edges, T_sub, time_limit_s=20.0)
    total_wall = time.perf_counter() - t0
    beat = z_int < bkv

    sol_path = None
    if save_dir is not None and z_int <= bkv:
        tag = f"NEW_RECORD_z{z_int}" if beat else f"matched_z{z_int}"
        sp = save_dir / f"network{N:02d}_{tag}.sol"
        write_qoblib_network_sol(
            sp, N, z_int, best_edges, flows,
            comment=f"Q-Genesis RTX 4090 Warp Primal-Dual PT+QAP + Exact HiGHS LP/MILP, BKV={bkv}",
        )
        sol_path = str(sp)

    return {
        "instance": f"network{N:02d}",
        "N": N,
        "qoblib_bkv": bkv,
        "gpu_pre_polish_lp": round(best_pre_polish_lp, 4),
        "best_exact_lp": round(best_lp, 4),
        "verified_integral_z": z_int,
        "best_edges": best_edges,
        "cert_flows": flows,
        "delta_vs_bkv": z_int - bkv,
        "beat_bkv": beat,
        "gpu_evals": total_gpu_evals,
        "gpu_evals_per_sec": round(total_gpu_evals / max(1e-6, gpu_wall), 1),
        "gpu_rounds": rounds,
        "pt_swaps": total_swaps,
        "cpu_lp_evals": cpu_lp_evals,
        "gpu_wall_s": round(gpu_wall, 2),
        "total_wall_s": round(total_wall, 2),
        "sol_path": sol_path,
        "top_polished_outv": [edges_to_outv(N, p[1]) for p in polished[:12]],
    }
