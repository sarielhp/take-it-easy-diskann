#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace {

struct Config {
    std::string graph_path;
    std::string base_path;
    std::string query_path;
    std::string gt_path;
    std::string out_json;
    std::string out_csv;
    float alpha = 1.2f;
    size_t num_pairs = 100000;
    size_t num_targets = 10000;
    uint32_t mono_max_exp = 2000;
    int threads = 1;
};

struct CSRGraph {
    uint32_t num_points = 0;
    uint32_t max_deg = 0;
    uint32_t start = 0;
    uint64_t frozen_pts = 0;
    std::vector<uint64_t> offsets;
    std::vector<uint32_t> edges;
};

struct FBin {
    uint32_t n = 0;
    uint32_t d = 0;
    std::vector<float> data;

    const float *vec(uint32_t idx) const {
        return data.data() + static_cast<size_t>(idx) * d;
    }
};

struct IBin {
    uint32_t nq = 0;
    uint32_t k = 0;
    std::vector<uint32_t> data;

    const uint32_t *row(uint32_t q) const {
        return data.data() + static_cast<size_t>(q) * k;
    }
};

struct Cand {
    float dist;
    uint32_t id;
    bool expanded;
};

struct SearchScratch {
    std::vector<uint8_t> state; // 0: unvisited, 1: dist cached, 2: enqueued in pool
    std::vector<float> dist_cache;
    std::vector<uint32_t> parent_id;
    std::vector<uint32_t> touched;
    std::vector<Cand> pool;

    explicit SearchScratch(size_t n)
        : state(n, 0), dist_cache(n, 0.0f), parent_id(n, UINT32_MAX) {
        touched.reserve(4096);
        pool.reserve(512);
    }

    void clear() {
        for (uint32_t id : touched) {
            state[id] = 0;
        }
        touched.clear();
        pool.clear();
    }
};

inline float l2_sq(const float *a, const float *b, uint32_t d) {
#ifdef __AVX2__
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= d; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
        sum1 = _mm256_fmadd_ps(d1, d1, sum1);
    }
    for (; i + 8 <= d; i += 8) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        sum0 = _mm256_fmadd_ps(d0, d0, sum0);
    }
    __m256 sum = _mm256_add_ps(sum0, sum1);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float res = _mm_cvtss_f32(s);
    for (; i < d; ++i) {
        float diff = a[i] - b[i];
        res += diff * diff;
    }
    return res;
#else
    float res = 0.0f;
    for (uint32_t i = 0; i < d; ++i) {
        float diff = a[i] - b[i];
        res += diff * diff;
    }
    return res;
#endif
}

FBin load_fbin(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open fbin: " << path << "\n";
        std::exit(1);
    }
    FBin out;
    in.read(reinterpret_cast<char *>(&out.n), sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&out.d), sizeof(uint32_t));
    size_t count = static_cast<size_t>(out.n) * out.d;
    out.data.resize(count);
    in.read(reinterpret_cast<char *>(out.data.data()), static_cast<std::streamsize>(count * sizeof(float)));
    if (!in) {
        std::cerr << "Truncated fbin: " << path << "\n";
        std::exit(1);
    }
    return out;
}

IBin load_ibin(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open ibin: " << path << "\n";
        std::exit(1);
    }
    IBin out;
    in.read(reinterpret_cast<char *>(&out.nq), sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&out.k), sizeof(uint32_t));
    size_t count = static_cast<size_t>(out.nq) * out.k;
    out.data.resize(count);
    in.read(reinterpret_cast<char *>(out.data.data()), static_cast<std::streamsize>(count * sizeof(uint32_t)));
    if (!in) {
        std::cerr << "Truncated ibin: " << path << "\n";
        std::exit(1);
    }
    return out;
}

CSRGraph load_graph(const std::string &path, uint32_t expected_points) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open graph: " << path << "\n";
        std::exit(1);
    }
    uint64_t expected_file_size = 0;
    CSRGraph g;
    in.read(reinterpret_cast<char *>(&expected_file_size), sizeof(uint64_t));
    in.read(reinterpret_cast<char *>(&g.max_deg), sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&g.start), sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&g.frozen_pts), sizeof(uint64_t));

    uint64_t bytes_read = sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint32_t) + sizeof(uint64_t);
    g.offsets.reserve(expected_points + 1);
    g.offsets.push_back(0);

    std::vector<uint32_t> tmp;
    while (bytes_read < expected_file_size) {
        uint32_t k = 0;
        in.read(reinterpret_cast<char *>(&k), sizeof(uint32_t));
        tmp.resize(k);
        if (k > 0) {
            in.read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(k * sizeof(uint32_t)));
        }
        g.edges.insert(g.edges.end(), tmp.begin(), tmp.end());
        g.offsets.push_back(g.edges.size());
        bytes_read += sizeof(uint32_t) * (static_cast<uint64_t>(k) + 1);
    }
    if (bytes_read != expected_file_size) {
        std::cerr << "Graph size mismatch: read " << bytes_read << " expected " << expected_file_size << "\n";
        std::exit(1);
    }
    g.num_points = static_cast<uint32_t>(g.offsets.size() - 1);
    return g;
}

inline void insert_into_pool(std::vector<Cand> &pool, uint32_t L, float dist, uint32_t id) {
    if (pool.size() == L && dist >= pool.back().dist) {
        return;
    }
    auto it = std::lower_bound(pool.begin(), pool.end(), dist,
                               [](const Cand &c, float d) { return c.dist < d; });
    pool.insert(it, Cand{dist, id, false});
    if (pool.size() > L) {
        pool.pop_back();
    }
}

struct BeamStats {
    uint64_t cmps = 0;
    uint64_t expansions = 0;
    uint64_t dead_ends = 0;
    uint64_t alpha_sq_ok = 0;
    uint64_t alpha_l2_ok = 0;
    uint64_t pstar_expansions = 0;
    uint64_t pstar_alpha_sq_ok = 0;
    uint64_t pstar_alpha_l2_ok = 0;
};

void check_pstar_shortcuts(const CSRGraph &g, const FBin &base, uint32_t u, uint32_t pstar_id,
                           const float *pstar_vec, float inv_alpha, float inv_alpha2, BeamStats &st) {
    if (pstar_vec == nullptr || u == pstar_id) {
        return;
    }
    float du_p = l2_sq(pstar_vec, base.vec(u), base.d);
    float best_dp = std::numeric_limits<float>::infinity();
    uint64_t beg = g.offsets[u];
    uint64_t end = g.offsets[u + 1];
    for (uint64_t ei = beg; ei < end; ++ei) {
        uint32_t w = g.edges[ei];
        if (w >= base.n) {
            continue;
        }
        float dw_p = (w == pstar_id) ? 0.0f : l2_sq(pstar_vec, base.vec(w), base.d);
        if (dw_p < best_dp) {
            best_dp = dw_p;
        }
    }
    st.pstar_expansions++;
    if (best_dp <= du_p * inv_alpha) {
        st.pstar_alpha_sq_ok++;
    }
    if (best_dp <= du_p * inv_alpha2) {
        st.pstar_alpha_l2_ok++;
    }
}

BeamStats run_beam_search(const CSRGraph &g, const FBin &base, const float *qvec, uint32_t L,
                          bool monotone_only, float alpha, SearchScratch &sc,
                          const float *pstar_vec = nullptr, uint32_t pstar_id = UINT32_MAX) {
    sc.clear();
    BeamStats st;

    float d_start = l2_sq(qvec, base.vec(g.start), base.d);
    st.cmps = 1;
    sc.state[g.start] = 2;
    sc.dist_cache[g.start] = d_start;
    sc.parent_id[g.start] = UINT32_MAX;
    sc.touched.push_back(g.start);
    sc.pool.push_back(Cand{d_start, g.start, false});

    const float inv_alpha = 1.0f / alpha;
    const float inv_alpha2 = 1.0f / (alpha * alpha);

    while (true) {
        size_t best_idx = sc.pool.size();
        for (size_t i = 0; i < sc.pool.size(); ++i) {
            if (!sc.pool[i].expanded) {
                best_idx = i;
                break;
            }
        }
        if (best_idx == sc.pool.size()) {
            break;
        }
        sc.pool[best_idx].expanded = true;
        uint32_t u = sc.pool[best_idx].id;
        float du = sc.pool[best_idx].dist;
        st.expansions++;

        uint64_t beg = g.offsets[u];
        uint64_t end = g.offsets[u + 1];
        float best_nbr_d = std::numeric_limits<float>::infinity();

        for (uint64_t ei = beg; ei < end; ++ei) {
            uint32_t w = g.edges[ei];
            if (w >= base.n) {
                continue;
            }
            float dw = 0.0f;
            if (sc.state[w] == 0) {
                dw = l2_sq(qvec, base.vec(w), base.d);
                st.cmps++;
                sc.state[w] = 1;
                sc.dist_cache[w] = dw;
                sc.touched.push_back(w);
            } else {
                dw = sc.dist_cache[w];
            }
            if (dw < best_nbr_d) {
                best_nbr_d = dw;
            }
            if (sc.state[w] < 2 && (!monotone_only || dw < du)) {
                sc.state[w] = 2;
                sc.parent_id[w] = u;
                insert_into_pool(sc.pool, L, dw, w);
            }
        }

        if (best_nbr_d >= du) {
            st.dead_ends++;
        }
        if (best_nbr_d <= du * inv_alpha) {
            st.alpha_sq_ok++;
        }
        if (best_nbr_d <= du * inv_alpha2) {
            st.alpha_l2_ok++;
        }
        check_pstar_shortcuts(g, base, u, pstar_id, pstar_vec, inv_alpha, inv_alpha2, st);
    }
    return st;
}

struct MonoReachSummary {
    uint32_t max_exp = 2000;
    double reached_pct = 0.0;
    double exhausted_pct = 0.0;
    double capped_pct = 0.0;
    double avg_exp_reached = 0.0;
};

MonoReachSummary analyze_mono_reach(const CSRGraph &g, const FBin &base, const FBin &query,
                                    const IBin &gt, uint32_t max_exp) {
    uint32_t nq = query.n;
    int nthreads = omp_get_max_threads();
    std::vector<SearchScratch> scratches;
    scratches.reserve(static_cast<size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        scratches.emplace_back(base.n);
    }

    uint64_t reached = 0, exhausted = 0, capped = 0, reached_exp_sum = 0;
    using Node = std::pair<float, uint32_t>;

#pragma omp parallel for reduction(+ : reached, exhausted, capped, reached_exp_sum) schedule(dynamic, 32)
    for (uint32_t q = 0; q < nq; ++q) {
        int tid = omp_get_thread_num();
        SearchScratch &sc = scratches[tid];
        sc.clear();

        const float *qvec = query.vec(q);
        uint32_t pstar = gt.row(q)[0];
        float d_gt0 = l2_sq(qvec, base.vec(pstar), base.d);
        float eps0 = 1e-5f * std::max(1.0f, d_gt0);

        float d_start = l2_sq(qvec, base.vec(g.start), base.d);
        if (g.start == pstar || d_start <= d_gt0 + eps0) {
            reached++;
            continue;
        }

        std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
        sc.state[g.start] = 2;
        sc.dist_cache[g.start] = d_start;
        sc.touched.push_back(g.start);
        pq.emplace(d_start, g.start);

        uint32_t exps = 0;
        bool found = false;
        while (!pq.empty() && exps < max_exp && !found) {
            auto [du, u] = pq.top();
            pq.pop();
            exps++;

            uint64_t beg = g.offsets[u];
            uint64_t end = g.offsets[u + 1];
            for (uint64_t ei = beg; ei < end; ++ei) {
                uint32_t w = g.edges[ei];
                if (w >= base.n) {
                    continue;
                }
                float dw = 0.0f;
                if (sc.state[w] == 0) {
                    dw = l2_sq(qvec, base.vec(w), base.d);
                    sc.state[w] = 1;
                    sc.dist_cache[w] = dw;
                    sc.touched.push_back(w);
                } else {
                    dw = sc.dist_cache[w];
                }
                if (sc.state[w] < 2 && dw < du) {
                    if (w == pstar || dw <= d_gt0 + eps0) {
                        found = true;
                        break;
                    }
                    sc.state[w] = 2;
                    pq.emplace(dw, w);
                }
            }
        }

        if (found) {
            reached++;
            reached_exp_sum += exps;
        } else if (pq.empty()) {
            exhausted++;
        } else {
            capped++;
        }
    }

    MonoReachSummary res;
    res.max_exp = max_exp;
    res.reached_pct = nq ? (100.0 * reached / nq) : 0.0;
    res.exhausted_pct = nq ? (100.0 * exhausted / nq) : 0.0;
    res.capped_pct = nq ? (100.0 * capped / nq) : 0.0;
    res.avg_exp_reached = reached ? (static_cast<double>(reached_exp_sum) / reached) : 0.0;
    return res;
}

struct PairwiseSummary {
    uint64_t total_pairs = 0;
    uint64_t direct_edges = 0;
    uint64_t navigable = 0;
    uint64_t local_min = 0;
    uint64_t alpha_sq_ok = 0;
    uint64_t alpha_l2_ok = 0;
    double mean_ratio = 0.0;
    double median_ratio = 0.0;
};

PairwiseSummary analyze_pairwise(const CSRGraph &g, const FBin &base, size_t num_pairs, float alpha) {
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<uint32_t> dist_id(0, base.n - 1);
    std::vector<uint32_t> us(num_pairs), vs(num_pairs);
    for (size_t i = 0; i < num_pairs; ++i) {
        uint32_t u = dist_id(rng);
        uint32_t v = dist_id(rng);
        while (v == u) {
            v = dist_id(rng);
        }
        us[i] = u;
        vs[i] = v;
    }

    std::vector<double> ratios(num_pairs, 0.0);
    std::vector<uint8_t> flags(num_pairs, 0);
    const float inv_alpha = 1.0f / alpha;
    const float inv_alpha2 = 1.0f / (alpha * alpha);

#pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < num_pairs; ++i) {
        uint32_t u = us[i];
        uint32_t v = vs[i];
        uint64_t beg = g.offsets[u];
        uint64_t end = g.offsets[u + 1];
        bool is_direct = false;
        for (uint64_t ei = beg; ei < end; ++ei) {
            if (g.edges[ei] == v) {
                is_direct = true;
                break;
            }
        }
        if (is_direct) {
            flags[i] = 1 | 2 | 4 | 8;
            ratios[i] = 0.0;
            continue;
        }
        const float *vp = base.vec(v);
        float d_uv = l2_sq(base.vec(u), vp, base.d);
        float best_d = std::numeric_limits<float>::infinity();
        for (uint64_t ei = beg; ei < end; ++ei) {
            uint32_t w = g.edges[ei];
            if (w >= base.n) {
                continue;
            }
            float dw = l2_sq(base.vec(w), vp, base.d);
            if (dw < best_d) {
                best_d = dw;
            }
        }
        uint8_t f = 0;
        if (best_d < d_uv) {
            f |= 2;
        }
        if (best_d <= d_uv * inv_alpha) {
            f |= 4;
        }
        if (best_d <= d_uv * inv_alpha2) {
            f |= 8;
        }
        flags[i] = f;
        ratios[i] = (d_uv > 0.0f && std::isfinite(best_d)) ? std::sqrt(static_cast<double>(best_d) / d_uv) : 1.0;
    }

    PairwiseSummary s;
    s.total_pairs = num_pairs;
    std::vector<double> non_direct_ratios;
    non_direct_ratios.reserve(num_pairs);
    double sum_ratio = 0.0;
    for (size_t i = 0; i < num_pairs; ++i) {
        uint8_t f = flags[i];
        if (f & 1) {
            s.direct_edges++;
        } else {
            non_direct_ratios.push_back(ratios[i]);
            sum_ratio += ratios[i];
        }
        if (f & 2) {
            s.navigable++;
        } else {
            s.local_min++;
        }
        if (f & 4) {
            s.alpha_sq_ok++;
        }
        if (f & 8) {
            s.alpha_l2_ok++;
        }
    }
    if (!non_direct_ratios.empty()) {
        s.mean_ratio = sum_ratio / non_direct_ratios.size();
        size_t mid = non_direct_ratios.size() / 2;
        std::nth_element(non_direct_ratios.begin(), non_direct_ratios.begin() + mid, non_direct_ratios.end());
        s.median_ratio = non_direct_ratios[mid];
    }
    return s;
}

struct InGraphSummary {
    size_t targets = 0;
    double greedy_reach_pct = 0.0;
    double greedy_avg_hops = 0.0;
    double greedy_stuck_dist_ratio = 0.0;
    double step_alpha_sq_pct = 0.0;
    double step_alpha_l2_pct = 0.0;
    double std_L10 = 0.0, mono_L10 = 0.0;
    double std_L50 = 0.0, mono_L50 = 0.0;
    double std_L100 = 0.0, mono_L100 = 0.0;
};

InGraphSummary analyze_in_graph(const CSRGraph &g, const FBin &base, size_t num_targets, float alpha) {
    std::mt19937_64 rng(123);
    std::uniform_int_distribution<uint32_t> dist_id(0, base.n - 1);
    std::vector<uint32_t> targets;
    targets.reserve(num_targets);
    std::vector<uint8_t> used(base.n, 0);
    used[g.start] = 1;
    while (targets.size() < num_targets && targets.size() + 1 < base.n) {
        uint32_t v = dist_id(rng);
        if (!used[v]) {
            used[v] = 1;
            targets.push_back(v);
        }
    }

    const float inv_alpha = 1.0f / alpha;
    const float inv_alpha2 = 1.0f / (alpha * alpha);

    uint64_t g_reached = 0, g_hops_sum = 0, g_steps = 0, g_asq = 0, g_al2 = 0, g_stuck = 0;
    double g_stuck_ratio_sum = 0.0;

#pragma omp parallel for reduction(+ : g_reached, g_hops_sum, g_steps, g_asq, g_al2, g_stuck, g_stuck_ratio_sum) schedule(dynamic, 64)
    for (size_t i = 0; i < targets.size(); ++i) {
        uint32_t v = targets[i];
        const float *vp = base.vec(v);
        uint32_t cur = g.start;
        float d_start = l2_sq(base.vec(cur), vp, base.d);
        float d_cur = d_start;
        uint32_t hops = 0;
        while (cur != v && hops < 500) {
            uint64_t beg = g.offsets[cur];
            uint64_t end = g.offsets[cur + 1];
            uint32_t best_w = UINT32_MAX;
            float best_d = d_cur;
            for (uint64_t ei = beg; ei < end; ++ei) {
                uint32_t w = g.edges[ei];
                if (w >= base.n) {
                    continue;
                }
                float dw = (w == v) ? 0.0f : l2_sq(base.vec(w), vp, base.d);
                if (dw < best_d) {
                    best_d = dw;
                    best_w = w;
                }
            }
            if (best_w == UINT32_MAX) {
                break;
            }
            g_steps++;
            if (best_d <= d_cur * inv_alpha) {
                g_asq++;
            }
            if (best_d <= d_cur * inv_alpha2) {
                g_al2++;
            }
            cur = best_w;
            d_cur = best_d;
            hops++;
        }
        g_hops_sum += hops;
        if (cur == v) {
            g_reached++;
        } else {
            g_stuck++;
            g_stuck_ratio_sum += (d_start > 0.0f) ? std::sqrt(static_cast<double>(d_cur) / d_start) : 0.0;
        }
    }

    auto beam_reach = [&](uint32_t L, bool mono) -> double {
        uint64_t hit = 0;
        int nthreads = omp_get_max_threads();
        std::vector<SearchScratch> scratches;
        scratches.reserve(static_cast<size_t>(nthreads));
        for (int t = 0; t < nthreads; ++t) {
            scratches.emplace_back(base.n);
        }
#pragma omp parallel for reduction(+ : hit) schedule(dynamic, 64)
        for (size_t i = 0; i < targets.size(); ++i) {
            int tid = omp_get_thread_num();
            uint32_t v = targets[i];
            run_beam_search(g, base, base.vec(v), L, mono, alpha, scratches[tid]);
            for (const auto &c : scratches[tid].pool) {
                if (c.id == v) {
                    hit++;
                    break;
                }
            }
        }
        return targets.empty() ? 0.0 : (100.0 * hit / targets.size());
    };

    InGraphSummary res;
    res.targets = targets.size();
    res.greedy_reach_pct = targets.empty() ? 0.0 : (100.0 * g_reached / targets.size());
    res.greedy_avg_hops = targets.empty() ? 0.0 : (static_cast<double>(g_hops_sum) / targets.size());
    res.greedy_stuck_dist_ratio = (g_stuck == 0) ? 0.0 : (g_stuck_ratio_sum / g_stuck);
    res.step_alpha_sq_pct = (g_steps == 0) ? 0.0 : (100.0 * g_asq / g_steps);
    res.step_alpha_l2_pct = (g_steps == 0) ? 0.0 : (100.0 * g_al2 / g_steps);
    res.std_L10 = beam_reach(10, false);
    res.mono_L10 = beam_reach(10, true);
    res.std_L50 = beam_reach(50, false);
    res.mono_L50 = beam_reach(50, true);
    res.std_L100 = beam_reach(100, false);
    res.mono_L100 = beam_reach(100, true);
    return res;
}

struct QuerySweepRow {
    std::string mode;
    uint32_t L = 0;
    double recall1 = 0.0;
    double recall10 = 0.0;
    double avg_cmps = 0.0;
    double avg_exp = 0.0;
    double exp_dead_end_pct = 0.0;
    double exp_alpha_sq_pct = 0.0;
    double exp_alpha_l2_pct = 0.0;
    double exp_pstar_alpha_sq_pct = 0.0;
    double exp_pstar_alpha_l2_pct = 0.0;
    double win_path_nonmono_pct = 0.0;
    double win_path_avg_uphill = 0.0;
    double win_path_avg_len = 0.0;
};

QuerySweepRow eval_queries(const CSRGraph &g, const FBin &base, const FBin &query, const IBin &gt,
                           uint32_t L, bool monotone_only, float alpha) {
    uint32_t nq = query.n;
    int nthreads = omp_get_max_threads();
    std::vector<SearchScratch> scratches;
    scratches.reserve(static_cast<size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        scratches.emplace_back(base.n);
    }

    uint64_t r1_hits = 0;
    double r10_sum = 0.0;
    uint64_t total_cmps = 0, total_exp = 0, total_dead = 0, total_asq = 0, total_al2 = 0;
    uint64_t total_pexp = 0, total_pasq = 0, total_pal2 = 0;
    uint64_t win_paths = 0, win_nonmono = 0, win_uphill_sum = 0, win_len_sum = 0;

#pragma omp parallel for reduction(+ : r1_hits, r10_sum, total_cmps, total_exp, total_dead, total_asq, total_al2, total_pexp, total_pasq, total_pal2, win_paths, win_nonmono, win_uphill_sum, win_len_sum) schedule(dynamic, 32)
    for (uint32_t q = 0; q < nq; ++q) {
        int tid = omp_get_thread_num();
        SearchScratch &sc = scratches[tid];
        const float *qvec = query.vec(q);
        const uint32_t *gt_row = gt.row(q);
        uint32_t pstar_id = gt_row[0];
        const float *pstar_vec = base.vec(pstar_id);
        BeamStats bst = run_beam_search(g, base, qvec, L, monotone_only, alpha, sc, pstar_vec, pstar_id);

        total_cmps += bst.cmps;
        total_exp += bst.expansions;
        total_dead += bst.dead_ends;
        total_asq += bst.alpha_sq_ok;
        total_al2 += bst.alpha_l2_ok;
        total_pexp += bst.pstar_expansions;
        total_pasq += bst.pstar_alpha_sq_ok;
        total_pal2 += bst.pstar_alpha_l2_ok;

        float d_gt0 = l2_sq(qvec, pstar_vec, base.d);
        float eps0 = 1e-5f * std::max(1.0f, d_gt0);
        if (!sc.pool.empty() && sc.pool[0].dist <= d_gt0 + eps0) {
            r1_hits++;
        }

        uint32_t k10 = std::min<uint32_t>(10, gt.k);
        float d_gt9 = l2_sq(qvec, base.vec(gt_row[k10 - 1]), base.d);
        float eps9 = 1e-5f * std::max(1.0f, d_gt9);
        uint32_t top_n = std::min<uint32_t>(10, static_cast<uint32_t>(sc.pool.size()));
        uint32_t hits10 = 0;
        for (uint32_t i = 0; i < top_n; ++i) {
            uint32_t cid = sc.pool[i].id;
            bool match = false;
            for (uint32_t j = 0; j < k10; ++j) {
                if (cid == gt_row[j]) {
                    match = true;
                    break;
                }
            }
            if (!match && sc.pool[i].dist <= d_gt9 + eps9) {
                match = true;
            }
            if (match) {
                hits10++;
            }
        }
        r10_sum += static_cast<double>(hits10) / k10;

        uint32_t win_id = UINT32_MAX;
        for (const auto &c : sc.pool) {
            if (c.id == pstar_id || c.dist <= d_gt0 + eps0) {
                win_id = c.id;
                break;
            }
        }
        if (win_id != UINT32_MAX) {
            win_paths++;
            uint32_t cur = win_id;
            uint32_t hops = 0;
            uint32_t uphill = 0;
            while (cur != g.start && hops < base.n) {
                uint32_t par = sc.parent_id[cur];
                if (par == UINT32_MAX) {
                    break;
                }
                if (sc.dist_cache[cur] > sc.dist_cache[par]) {
                    uphill++;
                }
                cur = par;
                hops++;
            }
            if (uphill > 0) {
                win_nonmono++;
            }
            win_uphill_sum += uphill;
            win_len_sum += hops;
        }
    }

    QuerySweepRow row;
    row.mode = monotone_only ? "monotone" : "standard";
    row.L = L;
    row.recall1 = nq ? (100.0 * r1_hits / nq) : 0.0;
    row.recall10 = nq ? (100.0 * r10_sum / nq) : 0.0;
    row.avg_cmps = nq ? (static_cast<double>(total_cmps) / nq) : 0.0;
    row.avg_exp = nq ? (static_cast<double>(total_exp) / nq) : 0.0;
    row.exp_dead_end_pct = total_exp ? (100.0 * total_dead / total_exp) : 0.0;
    row.exp_alpha_sq_pct = total_exp ? (100.0 * total_asq / total_exp) : 0.0;
    row.exp_alpha_l2_pct = total_exp ? (100.0 * total_al2 / total_exp) : 0.0;
    row.exp_pstar_alpha_sq_pct = total_pexp ? (100.0 * total_pasq / total_pexp) : 0.0;
    row.exp_pstar_alpha_l2_pct = total_pexp ? (100.0 * total_pal2 / total_pexp) : 0.0;
    row.win_path_nonmono_pct = win_paths ? (100.0 * win_nonmono / win_paths) : 0.0;
    row.win_path_avg_uphill = win_paths ? (static_cast<double>(win_uphill_sum) / win_paths) : 0.0;
    row.win_path_avg_len = win_paths ? (static_cast<double>(win_len_sum) / win_paths) : 0.0;
    return row;
}

Config parse_args(int argc, char **argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << a << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--graph") cfg.graph_path = next();
        else if (a == "--base") cfg.base_path = next();
        else if (a == "--query") cfg.query_path = next();
        else if (a == "--gt") cfg.gt_path = next();
        else if (a == "--out_json") cfg.out_json = next();
        else if (a == "--out_csv") cfg.out_csv = next();
        else if (a == "--alpha") cfg.alpha = std::stof(next());
        else if (a == "--pairs") cfg.num_pairs = std::stoull(next());
        else if (a == "--targets") cfg.num_targets = std::stoull(next());
        else if (a == "--mono_max_exp") cfg.mono_max_exp = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--threads") cfg.threads = std::stoi(next());
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            std::exit(1);
        }
    }
    if (cfg.graph_path.empty() || cfg.base_path.empty() || cfg.query_path.empty() ||
        cfg.gt_path.empty() || cfg.out_json.empty() || cfg.out_csv.empty()) {
        std::cerr << "Missing required arguments\n";
        std::exit(1);
    }
    return cfg;
}

} // namespace

int main(int argc, char **argv) {
    Config cfg = parse_args(argc, argv);
    omp_set_num_threads(cfg.threads);

    FBin base = load_fbin(cfg.base_path);
    FBin query = load_fbin(cfg.query_path);
    IBin gt = load_ibin(cfg.gt_path);
    CSRGraph g = load_graph(cfg.graph_path, base.n);

    double avg_deg = g.num_points ? static_cast<double>(g.edges.size()) / g.num_points : 0.0;
    PairwiseSummary pw = analyze_pairwise(g, base, cfg.num_pairs, cfg.alpha);
    InGraphSummary ig = analyze_in_graph(g, base, cfg.num_targets, cfg.alpha);
    MonoReachSummary mr = analyze_mono_reach(g, base, query, gt, cfg.mono_max_exp);

    const std::vector<uint32_t> Ls = {1, 2, 4, 10, 20, 50, 100, 200, 400};
    std::vector<QuerySweepRow> rows;
    rows.reserve(Ls.size() * 2);
    for (bool mono : {false, true}) {
        for (uint32_t L : Ls) {
            rows.push_back(eval_queries(g, base, query, gt, L, mono, cfg.alpha));
        }
    }

    {
        std::ofstream csv(cfg.out_csv);
        csv << "mode,L,recall1,recall10,avg_cmps,avg_exp,exp_dead_end_pct,exp_alpha_sq_pct,exp_alpha_l2_pct,"
            << "exp_pstar_alpha_sq_pct,exp_pstar_alpha_l2_pct,win_path_nonmono_pct,win_path_avg_uphill,win_path_avg_len\n";
        csv << std::fixed << std::setprecision(4);
        for (const auto &r : rows) {
            csv << r.mode << "," << r.L << "," << r.recall1 << "," << r.recall10 << ","
                << r.avg_cmps << "," << r.avg_exp << "," << r.exp_dead_end_pct << ","
                << r.exp_alpha_sq_pct << "," << r.exp_alpha_l2_pct << ","
                << r.exp_pstar_alpha_sq_pct << "," << r.exp_pstar_alpha_l2_pct << ","
                << r.win_path_nonmono_pct << "," << r.win_path_avg_uphill << ","
                << r.win_path_avg_len << "\n";
        }
    }

    {
        std::ofstream js(cfg.out_json);
        js << std::fixed << std::setprecision(4);
        js << "{\n"
           << "  \"num_points\": " << base.n << ",\n"
           << "  \"dim\": " << base.d << ",\n"
           << "  \"start\": " << g.start << ",\n"
           << "  \"avg_deg\": " << avg_deg << ",\n"
           << "  \"alpha\": " << cfg.alpha << ",\n"
           << "  \"pair_total\": " << pw.total_pairs << ",\n"
           << "  \"pair_direct_pct\": " << (100.0 * pw.direct_edges / pw.total_pairs) << ",\n"
           << "  \"pair_navigable_pct\": " << (100.0 * pw.navigable / pw.total_pairs) << ",\n"
           << "  \"pair_local_min_pct\": " << (100.0 * pw.local_min / pw.total_pairs) << ",\n"
           << "  \"pair_alpha_sq_pct\": " << (100.0 * pw.alpha_sq_ok / pw.total_pairs) << ",\n"
           << "  \"pair_alpha_l2_pct\": " << (100.0 * pw.alpha_l2_ok / pw.total_pairs) << ",\n"
           << "  \"pair_mean_ratio\": " << pw.mean_ratio << ",\n"
           << "  \"pair_median_ratio\": " << pw.median_ratio << ",\n"
           << "  \"ig_targets\": " << ig.targets << ",\n"
           << "  \"ig_greedy_reach_pct\": " << ig.greedy_reach_pct << ",\n"
           << "  \"ig_greedy_avg_hops\": " << ig.greedy_avg_hops << ",\n"
           << "  \"ig_greedy_stuck_dist_ratio\": " << ig.greedy_stuck_dist_ratio << ",\n"
           << "  \"ig_step_alpha_sq_pct\": " << ig.step_alpha_sq_pct << ",\n"
           << "  \"ig_step_alpha_l2_pct\": " << ig.step_alpha_l2_pct << ",\n"
           << "  \"ig_std_L10\": " << ig.std_L10 << ",\n"
           << "  \"ig_mono_L10\": " << ig.mono_L10 << ",\n"
           << "  \"ig_std_L50\": " << ig.std_L50 << ",\n"
           << "  \"ig_mono_L50\": " << ig.mono_L50 << ",\n"
           << "  \"ig_std_L100\": " << ig.std_L100 << ",\n"
           << "  \"ig_mono_L100\": " << ig.mono_L100 << ",\n"
           << "  \"mono_bf_max_exp\": " << mr.max_exp << ",\n"
           << "  \"mono_bf_r1_pct\": " << mr.reached_pct << ",\n"
           << "  \"mono_bf_exhausted_pct\": " << mr.exhausted_pct << ",\n"
           << "  \"mono_bf_capped_pct\": " << mr.capped_pct << ",\n"
           << "  \"mono_bf_avg_exp_reached\": " << mr.avg_exp_reached << "\n"
           << "}\n";
    }
    return 0;
}
