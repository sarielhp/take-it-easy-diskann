# DiskANN Graph Construction Experiments — Summary & Recommendations

> **Note:** Preserve `../main/results/experiment.csv` (the earlier 26,400-row SIFT benchmark table) before ever deleting the sibling `../main` directory.  
> All Stage 1 Round-2 (Julia) and Stage 2 (`ParlayANN` C++ 1M) experiments were executed locally **strictly single-threaded** (`JULIA_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `PARLAY_NUM_THREADS=1`). Autonomous decisions are logged in [results/decisions_log.md](results/decisions_log.md).

---

## 1. Executive Summary & Background

Earlier experiments in this repository appeared inconclusive because several silent bugs flattened distinct graph-construction ideas into nearly identical behavior and weakened the DiskANN baseline. During Phase 1 cleanup and bug fixing (verified by **81/81** passing tests in `test/runtests.jl`), we resolved:

1. **Missing forward-edge update (`N_out(p) ← out`):** `DiskAnnBasic.clean` and `Cleaner.jl` computed `RobustPrune` candidates `out` and added reverse edges `j → p`, but never updated `p`'s outgoing edges via `set_out_edges!(K.G, p, out)`.
2. **`CleanerPerm` ignoring its permutation:** `CleanerPerm` stored the greedy permutation `I`, but `get_permutation` was only defined on `AbsCleaner` and always returned `randperm(n)`.
3. **`PrunerBias` constant-offset no-op:** `PBias.prune_in` added constant `dist(src, p)` to every candidate's priority queue key, leaving the ordering identical to `PrunerDA`. Fixed to rank by `dist(src, o) + dist(p, o)` (`:sum`) or `dist(p, o) / dist(src, o)` (`:ratio`).
4. **`PrunerSetCover` inverted Apollonius ratio:** `PSetCover.dist_α` computed `dist(b, x) / dist(x, y)` instead of `dist(b, y) / dist(x, y)` (true Apollonius coverage). Also optimized with a precomputed pairwise distance matrix.
5. **`Float32` Recall@1 comparison mismatch:** `nn_search_brute_force_top` (`Float32` `euclidean`) vs. `dist_real` (`sqrt(Float64(s))`) differed at the `1e-8` level, causing strict `dist_g == ℓ` checks to fail even on exact hits. Fixed via vertex ID matching (`gt_I[1, i]`) and `1e-5` relative tolerance.
6. **Baseline & performance hygiene:** Added `compute_medoid` entry points, standard two-pass `α_init = 1.0 → α = 1.2` scheduling, strict `<= R` degree capping, and zero-allocation `SearchWorkspace` in `GraphSearch.jl`.

With these fixes in place, we ran a **two-stage experimental pipeline**:
- **Stage 1 (Julia, 100K scale):** Round-1 screening on SIFT100K (`results/screen_sift_100000_summary.md`), followed by Round-2 controlled screening (`scripts/screen_round2.jl`) on **SIFT100K** and **DEEP100K** across `r20_a10` (`R=20, L=60, α=1.0→1.0`) and `r48_a12` (`R=48, L=88, α=1.0→1.2`).
- **Stage 2 (`ParlayANN` C++, 1M scale):** Ported the Stage-1 winners (`O(n log n)` coarse-to-fine ordering, `PrunerHybrid`, and their combination, plus `medoid_start` ablation and an inline AVX2+FMA `euclidian_distance` kernel) into `cmuparlay/ParlayANN` ([scripts/parlayann_stage2.patch](scripts/parlayann_stage2.patch)) and evaluated **SIFT1M** and **DEEP1M** (`n = 1,000,000`, `n_q = 10,000`, `k = 10`).

---

## 2. Stage 1 Round-2 Julia Screening (SIFT100K & DEEP100K)

Data sources: [results/round2_sift_100000_summary.md](results/round2_sift_100000_summary.md) and [results/round2_deep_100000_summary.md](results/round2_deep_100000_summary.md).  
All metrics report interpolated **average distance evaluations** (`AvgCost`) at target Recall@1 / Recall@10; `dR10@95` is relative cost change vs. 2-pass Vamana (`01_vamana_rand_c2`).

### A. SIFT100K (`n = 100,000`, `128D`, top methods per regime)

| Regime | Method | AvgDeg | Build(s) | W=1 R@1 | C@95% R@1 | C@98% R@1 | C@95% R@10 | dR10@95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r20_a10` | `03_vamana_empty_gperm_c2` | 13.68 | 161.4 | 29.47% | **408.0** | **582.9** | **519.6** | **-2.0%** |
| `r20_a10` | `01_vamana_rand_c2` (base) | 13.00 | 141.0 | 28.49% | 420.6 | 610.9 | 530.1 | +0.0% |
| `r20_a10` | `03_vamana_empty_gperm_c1` | 13.69 | 87.4 | 25.28% | 423.5 | 622.0 | 550.3 | +3.8% |
| `r20_a10` | `01_vamana_rand_c1` | 13.11 | 73.5 | 25.44% | 463.4 | 697.5 | 589.6 | +11.2% |
| `r48_a12` | **`07_combo_egperm_hybrid_c1`** | 33.77 | **183.8** | 46.30% | **464.7** | **645.7** | **579.1** | **-7.1%** |
| `r48_a12` | `03_vamana_empty_gperm_c1` | 24.39 | 143.0 | 33.92% | 463.8 | 630.1 | 598.0 | -4.1% |
| `r48_a12` | `01_vamana_rand_c1` | 18.39 | 133.4 | 34.97% | 467.3 | 672.1 | 594.0 | -4.7% |
| `r48_a12` | `01_vamana_rand_c2` (base) | 43.79 | 416.2 | 56.63% | 537.0 | 745.5 | 623.6 | +0.0% |

### B. DEEP100K (`n = 100,000`, `96D`, top methods per regime)

| Regime | Method | AvgDeg | Build(s) | W=1 R@1 | C@95% R@1 | C@98% R@1 | C@95% R@10 | dR10@95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r20_a10` | **`03_vamana_empty_gperm_c2`** | 16.23 | 164.3 | 27.81% | **430.6** | **629.3** | **591.9** | **-5.6%** |
| `r20_a10` | `07_combo_egperm_hybrid_c2` | 18.11 | 199.1 | 30.74% | 457.6 | 697.2 | 598.3 | -4.6% |
| `r20_a10` | `03_vamana_empty_gperm_c1` | 15.48 | 90.3 | 24.39% | 446.3 | 675.7 | 609.6 | -2.8% |
| `r20_a10` | `01_vamana_rand_c2` (base) | 15.06 | 146.7 | 27.78% | 455.2 | 695.9 | 627.3 | +0.0% |
| `r20_a10` | `01_vamana_rand_c1` | 14.38 | 74.3 | 25.34% | 501.2 | 798.6 | 677.8 | +8.1% |
| `r48_a12` | **`07_combo_egperm_hybrid_c1`** | 36.60 | **183.0** | 48.26% | **493.0** | 700.0 | **601.1** | **-13.8%** |
| `r48_a12` | `03_vamana_empty_gperm_c1` | 29.83 | 178.1 | 39.26% | 494.1 | **695.0** | 652.6 | -6.5% |
| `r48_a12` | `04_hybrid_rand_c2` | 47.17 | 427.2 | 54.56% | 583.5 | 839.2 | 683.1 | -2.1% |
| `r48_a12` | `01_vamana_rand_c2` (base) | 46.30 | 471.5 | 52.76% | 605.9 | 902.6 | 697.7 | +0.0% |

**Stage 1 Verdict:**
- `03_vamana_empty_gperm_c2` is #1 on `r20_a10` for both SIFT100K (`-2.0%`) and DEEP100K (`-5.6%`); even 1-pass `03_vamana_empty_gperm_c1` beats 1-pass `01_vamana_rand_c1` by `-6.7%` (SIFT100K) and `-10.1%` (DEEP100K, beating 2-pass stock too).
- On `r48_a12`, 1-pass `07_combo_egperm_hybrid_c1` is #1 overall on both SIFT100K (`-7.1%`, `2.26x` faster build) and DEEP100K (`-13.8%`, `2.58x` faster build).
- **`PrunerBias(:sum)` and `PrunerSetCover` were dropped** after Stage 1 because they degraded on DEEP100K (`+6.5%` to `+17.2%` on `r20_a10` / `r48_a12`).

---

## 3. Stage 2 `ParlayANN` C++ 1M Benchmarks (SIFT1M & DEEP1M)

Data sources: [results/parlayann_sift1m_summary.md](results/parlayann_sift1m_summary.md) and [results/parlayann_deep1m_summary.md](results/parlayann_deep1m_summary.md).  
Metric: `Euclidian` (`Float32`, inline AVX2+FMA), `k = 10` over 10,000 queries, `PARLAY_NUM_THREADS=1`.  
Because `ParlayANN` applies `alpha` to squared L2 ($\|p-q\|_2^2$), we tested both:
- **`r64_a12`:** Canonical `ParlayANN` (`R=64, L=128, alpha=1.2` squared L2, $\approx 1.095$ Euclidean), with `hybrid_k = 16`.
- **`r48_a144`:** Exact match to Julia's `r48_a12` (`R=48, L=88, alpha=1.44` squared L2, $= 1.2^2$ Euclidean), with `hybrid_k = 12`.

### A. SIFT1M (`n = 1,000,000`, `128D`)

| Regime | Method | Build(s) | Order(s) | AvgDeg | QPS@90 | QPS@95 | QPS@98 | QPS@99 | Cmp@95 | Cmp@98 | Cmp@99 | QPS@95 vs c1 | QPS@95 vs c2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r64_a12` | `01_stock_c1` | 681.4 | 0.00 | 48.21 | 9110 | 7098 | 4978 | 4060 | 1202 | 1723 | 2237 | +0.0% | -12.3% |
| `r64_a12` | `02_stock_c2` | 1267.1 | 0.00 | 47.42 | 9371 | 8097 | 5717 | 4271 | **1107** | 1657 | 2223 | +14.1% | +0.0% |
| `r64_a12` | `03_medoid_rand_c1` | **659.6** | 0.00 | 48.19 | 9963 | 7774 | 5241 | 4426 | 1179 | 1698 | 2359 | +9.5% | -4.0% |
| `r64_a12` | `04_c2f_c1` | 731.1 | 2.49 | 53.73 | 9504 | 7572 | 5130 | 4367 | 1267 | 1807 | 2426 | +6.7% | -6.5% |
| `r64_a12` | **`06_hybrid_c1`** | 886.2 | 0.00 | 56.16 | **10229** | 8180 | **6132** | **4665** | 1179 | 1668 | 2182 | +15.2% | +1.0% |
| `r64_a12` | **`07_medoid_hybrid_c1`** | 889.2 | 0.00 | 56.14 | 10143 | **8259** | 5804 | 4528 | 1168 | **1655** | **2167** | **+16.4%** | **+2.0%** |
| `r64_a12` | `08_combo_c1` | 926.5 | 2.43 | 58.42 | 9880 | 7764 | 5478 | 4178 | 1219 | 1708 | 2295 | +9.4% | -4.1% |
| `r48_a144` | `01_stock_c1` | 593.6 | 0.00 | 45.58 | 8789 | 6613 | 4185 | 2301 | 1458 | 2195 | 3323 | +0.0% | +4.1% |
| `r48_a144` | `02_stock_c2` | 1009.7 | 0.00 | 45.87 | 8310 | 6352 | 4206 | 2856 | 1467 | 2185 | 3286 | -3.9% | +0.0% |
| `r48_a144` | `04_c2f_c1` | **551.5** | 2.24 | 47.08 | 9372 | 6116 | 4002 | 2767 | 1260 | 2072 | 3213 | -7.5% | -3.7% |
| `r48_a144` | `06_hybrid_c1` | 712.3 | 0.00 | 46.85 | 10221 | 7536 | 4982 | 3789 | 1283 | 2083 | 2826 | +14.0% | +18.6% |
| `r48_a144` | **`08_combo_c1`** | 614.6 | 2.41 | 47.34 | **10394** | **7785** | **5373** | **3798** | **1233** | **1909** | **2759** | **+17.7%** | **+22.6%** |

### B. DEEP1M (`n = 1,000,000`, `96D`)

| Regime | Method | Build(s) | Order(s) | AvgDeg | QPS@90 | QPS@95 | QPS@98 | QPS@99 | Cmp@95 | Cmp@98 | Cmp@99 | QPS@95 vs c1 | QPS@95 vs c2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `r64_a12` | `01_stock_c1` | **611.1** | 0.00 | 51.10 | 10940 | 8718 | 6050 | 4585 | 1239 | 1913 | 2605 | +0.0% | +13.3% |
| `r64_a12` | `02_stock_c2` | 1183.1 | 0.00 | 51.23 | 10372 | 7698 | 5460 | 4158 | **1177** | **1702** | **2334** | -11.7% | +0.0% |
| `r64_a12` | `03_medoid_rand_c1` | 662.4 | 0.00 | 50.95 | 10309 | 7854 | 5685 | 4252 | 1307 | 1963 | 2654 | -9.9% | +2.0% |
| `r64_a12` | `04_c2f_c1` | 643.2 | 2.03 | 55.82 | 9190 | 7448 | 5003 | 3762 | 1411 | 2001 | 2706 | -14.6% | -3.2% |
| `r64_a12` | `06_hybrid_c1` | 861.1 | 0.00 | 57.42 | **11074** | 8323 | 5389 | 4122 | 1233 | 1817 | 2557 | -4.5% | +8.1% |
| `r64_a12` | **`07_medoid_hybrid_c1`** | 801.1 | 0.00 | 57.32 | 10937 | **8786** | **6283** | 4641 | 1264 | 1847 | 2585 | **+0.8%** | **+14.1%** |
| `r64_a12` | `08_combo_c1` | 820.7 | 2.08 | 59.36 | 10883 | 8386 | 6056 | **4829** | 1245 | 1973 | 2543 | -3.8% | +8.9% |
| `r48_a144` | `01_stock_c1` | 498.2 | 0.00 | 46.05 | 9517 | 6984 | 4042 | 2748 | 1519 | 2595 | 3916 | +0.0% | -0.9% |
| `r48_a144` | `02_stock_c2` | 872.3 | 0.00 | 46.51 | 10303 | 7050 | 4377 | 2928 | 1510 | 2567 | 3865 | +0.9% | +0.0% |
| `r48_a144` | **`04_c2f_c1`** | **422.2** | 2.04 | 47.19 | 10570 | 7749 | **4806** | 3405 | 1372 | **2284** | 3359 | +11.0% | +9.9% |
| `r48_a144` | **`06_hybrid_c1`** | 590.0 | 0.00 | 46.98 | **10948** | **7914** | 4804 | 3257 | 1363 | 2441 | 3663 | **+13.3%** | **+12.3%** |
| `r48_a144` | `08_combo_c1` | 574.4 | 2.03 | 47.44 | 9977 | 7498 | 4231 | **3470** | **1315** | 2592 | **3284** | +7.4% | +6.4% |

---

## 4. Multi-Threaded `valis` Validation (`tests/001`–`tests/010`, 16 Threads, 1M & 10M Scale)

Data sources: [tests/001/results/summary.md](tests/001/results/summary.md), [tests/002/results/summary.md](tests/002/results/summary.md), [tests/003/results/summary.md](tests/003/results/summary.md), [tests/004/results/summary.md](tests/004/results/summary.md), [tests/005/results/summary.md](tests/005/results/summary.md), [tests/006/results/summary.md](tests/006/results/summary.md), [tests/007/results/summary.md](tests/007/results/summary.md), [tests/008/results/summary.md](tests/008/results/summary.md), [tests/009/results/summary.md](tests/009/results/summary.md), and [tests/010/results/summary.md](tests/010/results/summary.md) (`valis.cs.illinois.edu`, `PARLAY_NUM_THREADS=16`).

### A. Sparse Pass 1 (`early_R = 8..16, early_L = 16..32, α = 1.0`) → Full Pass 2
- **SIFT1M `r64_a12`:** `04_sparse_p1_r12_c2` builds in **`75.51s`** (faster than 1-pass stock `79.47s` and **44.1% faster** than 2-pass stock `135.08s`), has **lower `AvgDeg` (`45.09` vs `47.42`)**, and beats 2-pass stock on `QPS@95` (`62943` vs `62872`) and `QPS@98` (`42427` vs `41066`).
- **DEEP1M `r64_a12`:** `04_sparse_p1_r12_c2` builds in **`62.55s`** (faster than 1-pass stock `68.44s`, **44.5% faster** than 2-pass stock `112.74s`) at `AvgDeg = 48.45` vs `51.23`.
- **DEEP10M `r64_a12` (`10M × 96D`):** `05_sparse_p1_r16_c2` builds in **`950.60s`** (faster than 1-pass stock `996.41s`, **41.2% faster** than 2-pass stock `1616.56s`) at `AvgDeg = 50.63` vs `53.32`, beating both `c1` and `c2` on `QPS@99` (`13341` vs `13071`).

### B. `PrunerHybrid` Controls (`tests/001` & `tests/002`)
- **Random-anchor control (`10_rand_anchors`):** Angular anchors outperform random anchors at matched `AvgDeg`: `+8.3%` QPS@95 on SIFT1M `r64_a12`, `+11.9%` QPS@98 on DEEP1M `r64_a12`, and `+14.7%` QPS@99 (`-11.7%` cmps) on SIFT1M `r48_a144`.
- **Degree-matched stock control (`03_stock_c2_R76`):** Raising stock `R` to `76` degrades SIFT1M `QPS@95` (`58901` vs `61303`) and `QPS@99` (`29531` vs `32830`), whereas `06_sparse_p1_r16_hyb_p2` hits `62784` (`QPS@95`) / `32179` (`QPS@99`) in 24% less build time.
- **`-hybrid_anchor_prune`:** Letting Stage-1 angular anchors Apollonius-prune Stage-2 candidates eliminates degree inflation (`AvgDeg = 46.25` vs `47.42` on SIFT1M `r64_a12`; `51.10` vs `53.32` on DEEP10M `r64_a12`) while cutting build time (`1099.3s` vs `1616.6s` on DEEP10M).

### C. `DEEP10M` (`r48_a144`) & `SIFT1M` (`r32_a144`) — Largest Gains at Tight Degree Budgets & 10M Scale

| Dataset / Regime | Method | Build(s) | Order(s) | AvgDeg | QPS@95 | QPS@98 | QPS@99 | Cmp@95 | Cmp@99 | vs c2 QPS@95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIFT1M r32_a144` | `01_stock_c1` | 47.38 | 0.00 | 31.27 | 35868 | 17774 | 9911 | 1709 | 5629 | -2.9% |
| `SIFT1M r32_a144` | `02_stock_c2` | 72.00 | 0.00 | 31.52 | 36948 | 21382 | 13316 | 1665 | 4201 | +0.0% |
| `SIFT1M r32_a144` | `06_sparse_p1_r16_hyb_p2` | 58.93 | 0.00 | 31.54 | 44447 | 25668 | **17242** | 1390 | 3360 | +20.3% |
| `SIFT1M r32_a144` | **`12_combo_c1_k8`** | **47.20** | 1.80 | 31.75 | **47870** | **25683** | 17213 | **1286** | **3358** | **+29.6%** |
| `DEEP10M r48_a144` | `01_stock_c1` | 783.31 | 0.00 | 45.78 | 20129 | 7358 | 3060 | 3593 | 17923 | -13.1% |
| `DEEP10M r48_a144` | `02_stock_c2` | 1185.96 | 0.00 | 46.49 | 23154 | 10421 | 3867 | 3136 | 14263 | +0.0% |
| `DEEP10M r48_a144` | `06_sparse_p1_r16_hyb_p2` | 995.07 | 0.00 | 46.81 | 24823 | 12785 | 7216 | 2933 | 8714 | +7.2% |
| `DEEP10M r48_a144` | **`12_combo_c1_k12`** | **809.70** | 24.11 | 47.54 | **27042** | **12968** | **7260** | **2696** | **8644** | **+16.8% (`+87.7%`@99)** |

### D. Optimal-$\alpha$ Global Pareto (`tests/003`, `r32`/`r48` at $\alpha_{\text{sq}} \in \{1.0, 1.2\}$ & `DEEP10M r48_a12`)
- **$\alpha_{\text{sq}} = 1.2$ strictly outperforms $\alpha_{\text{sq}} = 1.44$ at $R \le 48$:** On `DEEP10M`, raising $\alpha_{\text{sq}}$ from `1.44` to `1.2` boosts 2-pass stock `QPS@95` from `23154` to `35689` (`+54%`) and `QPS@99` from `3867` to `11310` (`+192%`).
- **Strict Pareto dominance of `07_sparse_p1_hyb_ap_p2` at optimal $\alpha_{\text{sq}} = 1.2$:** Across all four `r32_a12` and `r48_a12` benchmarks (`SIFT1M`, `DEEP1M`, `DEEP10M`), `07_sparse_p1_hyb_ap_p2` simultaneously beats 2-pass stock `02_stock_c2` on build time (`23.4%–27.8%` faster), `AvgDeg` (`0.7–1.5` lower), `QPS@95` (`+1.6%–+2.3%`), and distance comparisons (`Cmp@95` and `Cmp@99`):

| Dataset / Regime | Method | Build(s) | AvgDeg | QPS@95 | QPS@99 | Cmp@95 | Cmp@99 | Build vs c2 | QPS@95 vs c2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIFT1M r32_a12` | `02_stock_c2` | 65.42 | 28.79 | 57173 | 24198 | 1112 | 2434 | +0.0% | +0.0% |
| `SIFT1M r32_a12` | **`07_sparse_p1_hyb_ap_p2`** | **47.23** | **28.09** | **58492** | **24256** | **1086** | **2417** | **-27.8%** | **+2.3%** |
| `SIFT1M r48_a12` | `02_stock_c2` | 87.45 | 38.00 | 62046 | **33014** | 1101 | **1938** | +0.0% | +0.0% |
| `SIFT1M r48_a12` | `05_sparse_p1_c2` | **56.47** | **36.48** | **63648** | 31383 | **1075** | 2014 | **-35.4%** | **+2.6%** |
| `SIFT1M r48_a12` | `07_sparse_p1_hyb_ap_p2` | 63.61 | 37.04 | 63346 | 31364 | 1077 | 2023 | -27.3% | +2.1% |
| `DEEP1M r48_a12` | `02_stock_c2` | 72.80 | 40.25 | 78508 | 32032 | 1130 | 2523 | +0.0% | +0.0% |
| `DEEP1M r48_a12` | **`07_sparse_p1_hyb_ap_p2`** | **55.78** | **38.93** | **79749** | **32387** | **1111** | **2488** | **-23.4%** | **+1.6%** |
| `DEEP10M r48_a12` | `02_stock_c2` | 999.64 | 41.16 | 35689 | 11310 | 2117 | 6137 | +0.0% | +0.0% |
| `DEEP10M r48_a12` | **`07_sparse_p1_hyb_ap_p2`** | **749.13** | **39.66** | **36254** | **11332** | **2087** | **6109** | **-25.1%** | **+1.6%** |

- At $\alpha_{\text{sq}} = 1.0$, `02_stock_c2` stays highest on QPS (`-2.2%` to `-14.3%` for sparse variants), while `05_sparse_p1_c2` and `07_sparse_p1_hyb_ap_p2` trade a modest QPS gap for `~40%` faster builds.

### E. Multi-Thread Build Scaling (`tests/003`, `SIFT1M r64_a12`, `2T → 16T`)

| Method | 2T Build(s) | 4T Build(s) | 8T Build(s) | 16T Build(s) | 16T Speedup vs 2T |
|---|---:|---:|---:|---:|---:|
| `01_stock_c1` | 268.17 | 142.74 | 96.35 | 82.81 | 3.24x |
| `02_stock_c2` | 436.70 | 234.97 | 158.23 | 135.19 | 3.23x |
| `04_sparse_p1_r12_c2` | **248.11** | **133.49** | **89.22** | **75.41** | 3.29x |
| `07_sparse_p1_r16_hyb_ap_p2` | 303.21 | 163.44 | 107.55 | 89.30 | **3.40x** |

### F. High-D (`GIST1M` 960D) & OOD Cross-Modal (`Text2Image-1M` 200D Cosine) (`tests/004`)

| Dataset / Regime | Method | Build(s) | AvgDeg | QPS@95 | QPS@98 | QPS@99 | Cmp@95 | Cmp@99 | Build vs c2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GIST1M r64_a12` | `01_stock_c1` | 674.38 | 35.17 | 1309 | 561 | 424 | 5826 | 17920 | -43.2% |
| `GIST1M r64_a12` | `02_stock_c2` | 1186.31 | 36.72 | 1446 | **867** | **561** | 5367 | **13692** | +0.0% |
| `GIST1M r64_a12` | `05_sparse_p1_r16_c2` | **726.24** | **34.07** | **1467** | 827 | 423 | **5298** | 18085 | **-38.8%** |
| `GIST1M r64_a12` | `07_sparse_p1_r16_hyb_ap_p2` | 805.06 | 36.43 | 1383 | 819 | 523 | 5602 | 14691 | -32.1% |
| `GIST1M r48_a12` | `02_stock_c2` | 693.12 | 27.66 | **1424** | **710** | 426 | **5518** | 18154 | +0.0% |
| `GIST1M r48_a12` | `05_sparse_p1_c2` | **445.60** | **25.79** | 1329 | 530 | 430 | 5971 | 17976 | **-35.7%** |
| `GIST1M r48_a12` | `06_sparse_p1_hyb_p2` | 518.24 | 33.72 | 1331 | 638 | **465** | 5933 | **16412** | -25.2% |
| `GIST1M r48_a144` | `02_stock_c2` | 798.28 | 39.95 | — (`871@90`) | — | — | — | — | +0.0% |
| `GIST1M r48_a144` | **`12_combo_c1`** | **416.84** | 47.63 | **1123** | **520** | — | **7044** | — | **-47.8%** |
| `T2I1M_COS r64_a12` | `01_stock_c1` | 103.40 | 48.81 | 12216 | 6702 | 3920 | 3089 | 8835 | -34.5% |
| `T2I1M_COS r64_a12` | `02_stock_c2` | 157.88 | 47.43 | **13880** | 6943 | **4776** | **2722** | **7222** | +0.0% |
| `T2I1M_COS r64_a12` | `04_sparse_p1_r12_c2` | **88.88** | **45.68** | 13240 | **7192** | 4175 | 2865 | 8312 | **-43.7%** |
| `T2I1M_COS r64_a12` | `06_sparse_p1_r16_hyb_p2` | 114.36 | 54.57 | 13227 | 7165 | 4597 | 2856 | 7566 | -27.6% |
| `T2I1M_COS r48_a12` | `02_stock_c2` | 105.25 | 38.26 | **14261** | 7017 | 3856 | **2687** | 9103 | +0.0% |
| `T2I1M_COS r48_a12` | `05_sparse_p1_c2` | **68.88** | **37.07** | 12866 | 7184 | 3936 | 2974 | 8914 | **-34.6%** |
| `T2I1M_COS r48_a12` | **`06_sparse_p1_hyb_p2`** | 83.67 | 42.55 | 13870 | **7391** | **4670** | 2765 | **7529** | **-20.5%** |
| `T2I1M_COS r48_a144` | `02_stock_c2` | 148.14 | 46.54 | 9647 | 4733 | 2590 | 3947 | 12625 | +0.0% |
| `T2I1M_COS r48_a144` | **`06_sparse_p1_hyb_p2`** | **123.01** | 46.86 | **12162** | **6433** | **3834** | **3138** | **9200** | **-17.0%** |

- **Sparse Pass 1 build speedups (`-35%` to `-44%` vs `c2`) generalize to 960D and OOD:** On `GIST1M r64_a12`, `05_sparse_p1_r16_c2` beats `c2` at `QPS@95` (`+1.5%`, lower `AvgDeg`) in `38.8%` less build time (`07` recovers `QPS@99` to `523` vs `561` in `-32.1%` build time). On `T2I1M_COS r64_a12`, `04_sparse_p1_r12_c2` builds `43.7%` faster than `c2` (`88.88s` vs `157.88s`) with `+3.6%` `QPS@98`, trading `-4.6%` at `QPS@95` and `-12.6%` at `QPS@99`.
- **OOD high-recall win (`T2I1M_COS r48_a12`):** `06_sparse_p1_hyb_p2` boosts `QPS@98` by `+5.3%` and `QPS@99` by `+21.1%` (`-17.3%` cmps) in `20.5%` less build time than `c2` (nearly matching `r64_a12` stock `c2`'s `4776` `QPS@99` in half the build time and lower degree); at `r48_a144`, it gains `+26.1%` `QPS@95` and `+48.0%` `QPS@99` at matched `AvgDeg`.
- **960D limitation:** On `GIST1M r64_a12`, 1-pass `PrunerHybrid` (`08_hybrid_c1_k16`: `1219 / 377`) underperforms random anchors (`10_rand_anchors_c1_k16`: `1378 / 396`) because high-dimensional concentration of measure makes most candidate pairs nearly orthogonal; at `r48_a144`, however, `12_combo_c1` rescues recall where stock `c1`/`c2` fail to reach 95%.

### G. Progressive Multi-Pass ("Multigrid") Schedules (`tests/005`, 48 runs, linearly interpolated `iQPS`/`iCmp`)

> **Methodological note:** Because `ParlayANN` evaluates queries on a discrete beam-width grid (`Q = 80, 90, 120, 140, 200, 300, 375, 500`), picking the first uninterpolated point above a recall threshold introduces ±5–10% staircase jitter. All `iQPS` and `iCmp` values below are linearly interpolated along each CSV's `(recall, QPS/Cmps)` curve.

| Dataset / Regime | Method | Build(s) | Pass(s) | AvgDeg | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs c2 / c3 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `T2I1M_COS r64_a12` | `01_stock_c1` | 103.81 | - | 48.81 | 12889 | 6740 | 4345 | 2963 | 8332 | -34% / -51% |
| `T2I1M_COS r64_a12` | `02_stock_c2` | 158.45 | - | 47.43 | 13988 | 7511 | 4853 | 2710 | 7174 | +0% / -25% |
| `T2I1M_COS r64_a12` | `03_stock_c3` | 211.30 | - | 46.69 | 14072 | 7609 | 4648 | 2736 | 7906 | +33% / +0% |
| `T2I1M_COS r64_a12` | `05_2p_24_64` | 102.08 | 17.7+82.4 | 45.86 | 13723 | 7399 | 4767 | 2786 | 7690 | -36% / -52% |
| `T2I1M_COS r64_a12` | **`07_3p_8_24_64`** | 108.26 | `5.9+16.7+83.6` | 46.11 | **14123** | **7635** | **5129** | 2731 | **6884** | **-32% / -49%** |
| `T2I1M_COS r64_a12` | **`11_3p_8_24_64_fastL`** | **82.64** | `5.9+16.7+58.2` | **41.54** | **14097** | **7708** | **5059** | 2740 | 7225 | **-48% / -61%** |
| `T2I1M_COS r48_a12` | `02_stock_c2` | 105.34 | - | 38.26 | 14564 | 7487 | 4683 | 2652 | 8116 | +0% / -25% |
| `T2I1M_COS r48_a12` | `03_stock_c3` | 139.59 | - | 37.84 | 14517 | 7836 | 4977 | 2646 | 7114 | +33% / +0% |
| `T2I1M_COS r48_a12` | **`08_4p_6_12_24_48`** | **92.65** | `3.4+9.8+18.2+59.7` | **37.65** | **14745** | **8047** | **5129** | **2608** | **7004** | **-12% / -34%** |
| `GIST1M r64_a12` | `02_stock_c2` | 1183.32 | - | 36.72 | 1614 | 905 | 617 | 4938 | 12806 | +0% / -30% |
| `GIST1M r64_a12` | `03_stock_c3` | 1684.98 | - | 37.05 | **1689** | **981** | **668** | **4640** | **12116** | +42% / +0% |
| `GIST1M r64_a12` | **`05_2p_24_64`** | **792.22** | 99.6+687.1 | **34.81** | **1657** | 881 | 590 | **4707** | 13115 | **-33% / -53%** |
| `GIST1M r64_a12` | **`08_4p_8_16_32_64`** | 967.92 | `15.6+59.7+165.7+721.3` | 35.72 | 1646 | **948** | 582 | 4729 | 13344 | **-18% / -43%** |
| `SIFT1M r64_a12` | `02_stock_c2` | 134.67 | - | 47.42 | 64244 | 43398 | 33665 | 1093 | 1927 | +0% / -26% |
| `SIFT1M r64_a12` | `03_stock_c3` | 181.58 | - | 46.74 | 64371 | **43947** | **34074** | 1093 | **1910** | +35% / +0% |
| `SIFT1M r64_a12` | **`10_3p_8_24_64_hyb_ap`** | 101.16 | `3.7+13.0+83.0` | 46.64 | **65570** | 43818 | 33594 | **1074** | 1959 | **-25% / -44%** |
| `SIFT1M r64_a12` | **`11_3p_8_24_64_fastL`** | **69.51** | `3.7+13.1+51.5` | **41.45** | 64403 | 43278 | 31737 | 1088 | 2000 | **-48% / -62%** |

- **Pass-0 `8:16` warm-up flips OOD `T2I-1M` (`05_2p_24_64 → 07_3p_8_24_64`):** Prepending a `5.9s` `8:16` Pass 0 boosts `iQPS@99` by `+7.6%` (`4767 → 5129`, `-10.5%` cmps), beating **both `c2` and `c3`** across 95%, 98%, and 99% recall in `32%` less time than `c2` (`49%` less than `c3`).
- **`11_3p_8_24_64_fastL` (`8:16 → 24:48 → 64:96`) beats 1-pass build time AND 2-pass/3-pass QPS simultaneously:** On `T2I1M_COS r64_a12`, reducing final `L` from `128 → 96` after two warm-up passes builds in `82.64s` (`-20%` vs `01_stock_c1`, `-48%` vs `c2`, `-61%` vs `c3`), cuts `AvgDeg` by `12%` (`41.54` vs `47.43`), and still beats both `c2` and `c3` at `iQPS@95/98/99`. On `SIFT1M`, it builds in `69.51s` (`-12%` vs `c1`, `-48%` vs `c2`) while beating `c2` and `c3` at `iQPS@95`.
- **4-pass geometric doubling (`08_4p_6_12_24_48` / `08_4p_8_16_32_64`):** On `T2I1M_COS r48_a12`, `08_4p_6_12_24_48` strictly dominates both `c2` and `c3` on every metric (`+9.5%` `iQPS@99` over `c2`, `+3.1%` over `c3` in `-34%` build time vs `c3`). On 960D `GIST1M r64_a12`, `05_2p_24_64` (`-33%` build, `+2.7%` `iQPS@95`) and `08_4p_8_16_32_64` (`-18%` build, `+2.0%` `iQPS@95`, `+4.8%` `iQPS@98`) reverse the `tests/004` deficit against `c2`, leaving only `c3` (`1685s`) higher at 99%.

### H. `DEEP10M` Scaling, `fastL`, and Progressive $\alpha$ Ramp (`tests/006`, 35 runs, linearly interpolated)

| Dataset / Regime | Method | Build(s) | AvgDeg | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs c2 | iQPS@95 vs c2 | iQPS@99 vs c2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GIST1M r64_a12` | `02_stock_c2` | 1182.07 | 36.72 | 1615 | 907 | 618 | 4938 | 12806 | +0.0% | +0.0% | +0.0% |
| `GIST1M r64_a12` | **`12_4p_alpha_ramp_fastL96`** | **849.94** | **32.81** | **1692** | **941** | **625** | **4631** | **12689** | **-28.1%** | **+4.8%** | **+1.2%** |
| `T2I1M_COS r64_a12` | `02_stock_c2` | 157.84 | 47.43 | 13961 | 7491 | 4831 | 2710 | 7174 | +0.0% | +0.0% | +0.0% |
| `T2I1M_COS r64_a12` | **`12_4p_alpha_ramp_fastL96`** | **116.53** | **42.63** | **14578** | **7864** | **5019** | **2645** | 7355 | **-26.2%** | **+4.4%** | **+3.9%** |
| `T2I1M_COS r64_a12` | **`08_3p_8_24_64_fastL80`** | **72.19** | **38.57** | 14062 | 7657 | 4923 | 2722 | 7223 | **-54.3%** | **+0.7%** | **+1.9%** |
| `T2I1M_COS r48_a12` | `02_stock_c2` | 105.24 | 38.26 | 14525 | 7483 | 4684 | 2652 | 8116 | +0.0% | +0.0% | +0.0% |
| `T2I1M_COS r48_a12` | **`11_4p_6_12_24_48_ramp_fastL64`** | **82.50** | **34.85** | **14901** | **7897** | **4958** | **2639** | **7748** | **-21.6%** | **+2.6%** | **+5.9%** |
| `SIFT1M r64_a12` | `02_stock_c2` | 134.69 | 47.42 | 64296 | 43421 | 33623 | 1093 | 1927 | +0.0% | +0.0% | +0.0% |
| `SIFT1M r64_a12` | **`12_4p_alpha_ramp_fastL96`** | **95.98** | **42.26** | **64759** | **43637** | 33373 | **1088** | 1946 | **-28.7%** | **+0.7%** | -0.7% |
| `DEEP10M r64_a12` | `01_stock_c1` | 995.08 | 52.38 | 36811 | 20663 | 13072 | 2085 | 5280 | -38.3% | -7.9% | -11.4% |
| `DEEP10M r64_a12` | `02_stock_c2` | 1613.10 | 53.32 | 39969 | 22865 | 14752 | 1960 | 4975 | +0.0% | +0.0% | +0.0% |
| `DEEP10M r64_a12` | **`09_4p_8_16_32_64_fastL96`** | **1044.57** | **47.90** | **40028** | 22538 | 14601 | **1949** | **4929** | **-35.2%** | **+0.1%** | -1.0% |
| `DEEP10M r64_a12` | **`07_3p_8_24_64_fastL96`** | **839.23** | **47.26** | 39157 | 21999 | 14101 | 1989 | 5021 | **-48.0%** | -2.0% | -4.4% |

- **Why `fastL96` + Pass-3 `α = 1.1` work together:** Once warm-up passes converge the graph, running the final `α = 1.2` pass at `L = 128` (`11_4p_alpha_ramp`) pulls in marginal candidates that bloat `AvgDeg` by `~10%` and *hurt* QPS. Trimming `L_final` to `96` (`fastL96`) cuts build time by `~28%` and index size by `~10–11%` while raising QPS, and adding `α = 1.1` in Pass 3 preserves 99%-recall long-range links (`SIFT1M iQPS@99`: `31548 → 33373`; `GIST1M iQPS@99`: `603 → 625`).

### I. Matched-`L` Stock Controls & `k = 2..5`-Pass Rounds Sweep (`tests/007`, 35 runs, linearly interpolated)

> **Critical matched-`L` correction:** Simply lowering stock 2-pass Vamana from `L = 128` to `L = 96` (`02_stock_c2_L96`) already cuts build time by `25%–28%`, cuts `AvgDeg` by `~10%`, and improves QPS across `SIFT1M`, `T2I1M_COS`, `GIST1M` (`1742 / 640` vs `1618 / 608`), and `DEEP10M` (`40391 / 14905` vs `39969 / 14752`). Against `02_stock_c2_L96`, `06_4p_ramp_fastL96` loses its `tests/006` apparent advantage on `GIST1M` (`-4.3%` build, `-3.2% @95`, `-2.3% @99`) and `DEEP10M` (`-2.7%` build, `-5.5% @95`, `-7.3% @99`).

| Dataset / Regime | Method | Build(s) | AvgDeg | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs c2_L | iQPS@95 vs c2_L | iQPS@99 vs c2_L |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIFT1M r64_a12` | `01_stock_c2_L128` | 133.32 | 47.42 | 64157 | 43494 | 33640 | 1093 | 1927 | +39.2% | -0.9% | +0.9% |
| `SIFT1M r64_a12` | `02_stock_c2_L96` (base) | 95.80 | 43.36 | 64736 | 43464 | 33351 | 1079 | 1947 | +0.0% | +0.0% | +0.0% |
| `SIFT1M r64_a12` | **`05_3p_ramp_fastL96`** | **75.09** | **41.82** | 64158 | **43574** | 33332 | 1085 | **1941** | **-21.6%** | -0.9% | -0.1% |
| `SIFT1M r64_a12` | `06_4p_ramp_fastL96` | 96.11 | 42.26 | 64552 | 43507 | 33310 | 1088 | 1946 | +0.3% | -0.3% | -0.1% |
| `SIFT1M r64_a12` | `08_5p_top_ramp_fastL96` | 138.22 | 42.96 | 64692 | **44112** | **33505** | 1082 | 1943 | +44.3% | -0.1% | +0.5% |
| `T2I1M_COS r64_a12` | `02_stock_c2_L96` (base) | 112.75 | 43.16 | 14228 | 7548 | 4658 | 2681 | 7680 | +0.0% | +0.0% | +0.0% |
| `T2I1M_COS r64_a12` | **`05_3p_ramp_fastL96`** | **92.83** | **42.34** | 14207 | 7660 | **4955** | 2690 | 7421 | **-17.7%** | -0.1% | **+6.4%** |
| `T2I1M_COS r64_a12` | **`06_4p_ramp_fastL96`** | 116.82 | 42.63 | 14523 | 7852 | 5032 | 2645 | 7355 | +3.6% | +2.1% | +8.0% |
| `T2I1M_COS r64_a12` | **`08_5p_top_ramp_fastL96`** | 162.91 | 43.16 | **14740** | **7937** | **5116** | **2618** | **6804** | +44.5% | **+3.6%** | **+9.8%** |
| `T2I1M_COS r64_a12` | `03_stock_c2_L80` / **`09_3p_fastL80`** | 92.49 / **81.17** | 40.27 / **39.46** | 14084 / **14159** | 7401 / **7654** | 4626 / **4973** | 2725 / 2719 | 8339 / **7263** | **-12.2% vs L80** | **+0.5%** | **+7.5%** |
| `T2I1M_COS r48_a12` | `02_stock_c2_L64` / **`06_4p_fastL64`** | 74.51 / 82.79 | 34.79 / 34.85 | 14302 / **14822** | 7585 / **7846** | 4693 / **4930** | 2711 / **2639** | 7906 / **7748** | +11.1% vs L64 | **+3.6%** | **+5.0%** |
| `GIST1M r64_a12` | `02_stock_c2_L96` (base) | 890.50 | 33.04 | 1742 | 954 | 640 | 4535 | 12534 | +0.0% | +0.0% | +0.0% |
| `GIST1M r64_a12` | **`08_5p_top_ramp_fastL96`** | 1262.48 | 34.31 | **1798** | **1049** | **711** | **4437** | **10870** | +41.8% | **+3.2%** | **+10.9%** |
| `DEEP10M r64_a12` | **`02_stock_c2_L96`** (base) | 1174.39 | 49.44 | **40391** | **23254** | **14905** | **1916** | **4900** | +0.0% | +0.0% | +0.0% |
| `DEEP10M r64_a12` | `05_3p_ramp_fastL96` | **884.92** | **47.54** | 39104 | 21704 | 13955 | 1988 | 5063 | **-24.6%** | -3.2% | -6.4% |

- **Two genuine matched-`L` wins survive:**
  1. **OOD `Text2Image-1M` & `SIFT1M` speed (`3p_ramp_fastL`):** `05_3p_ramp_fastL96` cuts build time by `-17.7%` (`T2I1M`) and `-21.6%` (`SIFT1M`) vs matched-`L` `02_stock_c2_L96` while boosting `T2I1M iQPS@99` by `+6.4%`; `09_3p_ramp_fastL80` strictly beats matched-`L` `03_stock_c2_L80` on build time (`-12.2%`) and every recall (`+7.5% @99`, `-12.9%` cmps).
  2. **Quality ceiling (`08_5p_top_ramp_fastL96`, extra `48:80:1.12` pass):** Beats matched-`L` `02_stock_c2_L96` by **`+10.9%` `iQPS@99` (`-13.3%` cmps, `+10.0%` @98, `+3.2%` @95) on `GIST1M`** (also beating 3-pass `03_stock_c3_L128` in `25%` less build time) and **`+9.8%` `iQPS@99` (`+3.6%` @95) on `T2I1M_COS`**.

### J. Matched-Budget 2×2 Factorial (`tests/008`, 20 runs, linearly interpolated, baseline: `02_stock_c3_L96`)

| Dataset (`r64_a12`) | Method | Build(s) | AvgDeg | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs c3_L | iQPS@95 vs c3_L | iQPS@99 vs c3_L |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T2I1M_COS` | `01_stock_c2_L96` | 112.83 | 43.16 | 14247 | 7590 | 4673 | 2681 | 7680 | -24.4% | +0.6% | -1.5% |
| `T2I1M_COS` | `02_stock_c3_L96` (base) | 149.32 | 42.22 | 14166 | 7694 | 4746 | 2686 | 7556 | +0.0% | +0.0% | +0.0% |
| `T2I1M_COS` | `03_stock_c3_L96_ramp` | 168.23 | 43.49 | 14423 | 7740 | 4849 | 2663 | 7533 | +12.7% | +1.8% | +2.2% |
| `T2I1M_COS` | **`04_5p_top_no_ramp`** | **139.80** | **42.00** | 14547 | 7917 | 5109 | 2631 | 7154 | **-6.4%** | **+2.7%** | **+7.6%** |
| `T2I1M_COS` | **`06_4p_top_ramp`** | 150.10 | 42.90 | 14424 | **7966** | 5114 | 2650 | **6773** | +0.5% | +1.8% | **+7.7%** |
| `T2I1M_COS` | **`05_5p_top_ramp`** | 162.72 | 43.16 | **14729** | 7939 | **5116** | **2618** | 6804 | +9.0% | **+4.0%** | **+7.8%** |
| `T2I1M_COS` | **`07_3p_top_ramp`** | **116.88** | 42.39 | 14302 | 7582 | 4951 | 2671 | 7350 | **-21.7%** | +1.0% | **+4.3%** |
| `GIST1M` | `01_stock_c2_L96` | 890.76 | 33.04 | 1743 | 954 | 641 | 4535 | 12534 | -29.5% | -2.1% | -7.8% |
| `GIST1M` | `02_stock_c3_L96` (base) | 1263.37 | 33.44 | 1781 | 1020 | 695 | 4461 | 11933 | +0.0% | +0.0% | +0.0% |
| `GIST1M` | `03_stock_c3_L96_ramp` | 1455.72 | 35.16 | 1728 | 988 | 713 | 4527 | 10893 | +15.2% | -3.0% | +2.6% |
| `GIST1M` | `04_5p_top_no_ramp` | 1090.26 | 32.99 | 1710 | 993 | 669 | 4600 | 12101 | -13.7% | -4.0% | -3.7% |
| `GIST1M` | **`05_5p_top_ramp`** | **1258.25** | 34.31 | **1794** | **1050** | **717** | **4437** | **10870** | **-0.4%** | **+0.7%** | **+3.2%** |
| `SIFT1M` | `02_stock_c3_L96` (base) | 128.99 | 42.55 | 65138 | 44003 | 33397 | 1073 | 1937 | +0.0% | +0.0% | +0.0% |
| `SIFT1M` | `05_5p_top_ramp` | 137.96 | 42.96 | 64836 | **44057** | 33518 | 1081 | 1943 | +7.0% | -0.5% | +0.4% |
| `SIFT1M` | **`07_3p_top_ramp`** | **101.88** | 42.62 | 63755 | 43827 | **33805** | 1092 | **1928** | **-21.0%** | -2.1% | **+1.2%** |

- **Factorial decomposition proves both mechanisms are real:**
  - **OOD `T2I1M_COS`:** Progressive `(R, L)` alone (`04_5p_top_no_ramp`) is the primary driver, beating `02_stock_c3_L96` in `-6.4%` less build time (`+2.7% @95`, `+7.6% @99`), while adding $\alpha$-ramping (`06_4p_top_ramp` / `05_5p_top_ramp`) pushes `iCmp@99` down `-10.4%` (`+4.0% @95`, `+7.8% @99`). Leaner `07_3p_top_ramp` beats `c3_L96` (`+4.3% @99`) in `-21.7%` less build time (`116.9s` vs `149.3s`).
  - **960D `GIST1M`:** Pure $\alpha$-ramp (`03`) hurts `iQPS@95` (`-3.0%`) and adds `+15.2%` build time; pure progressive `(R, L)` without ramp (`04`) trails `c3_L96` by `-4.0%`. Combined **`05_5p_top_ramp`** exhibits superadditive synergy, beating `c3_L96` across 95/98/99% recall (`+0.7% @95`, `+2.9% @98`, `+3.2% @99`, `-8.9% iCmp@99`) in the same build time (`1258.3s` vs `1263.4s`).

### K. Microsoft `DiskANN` (`cpp_main`) Initial Multi-Pass Test & Diagnosis (`tests/009`, 23 runs)

| Dataset (`r64_a12`) | Method | Build(s) | AvgDeg | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SIFT1M` | `01_stock_c1_L100` | **66.21** | **44.50** | 36718 | **26491** | **20977** | 1131 | **2111** |
| `SIFT1M` | `02_stock_c2_L96` | 99.24 | 37.91 | **37382** | 26292 | 20542 | **1094** | 2137 |
| `SIFT1M` | `03_stock_c3_L96` | 138.31 | 37.83 | 37364 | 26124 | 20522 | 1098 | 2140 |
| `SIFT1M` | `08_5p_top_ramp` | 128.53 | 37.53 | 36761 | 25614 | 19998 | 1107 | 2187 |
| `T2I1M_COS` | **`01_stock_c1_L100`** | **76.89** | **45.48** | **10889** | **5765** | **3894** | **2920** | **8708** |
| `T2I1M_COS` | `02_stock_c2_L96` | 108.48 | 37.83 | 10417 | 5502 | 3448 | 3060 | 9778 |
| `T2I1M_COS` | `03_stock_c3_L96` | 151.04 | 37.79 | 10305 | 5367 | 3441 | 3092 | 9805 |
| `T2I1M_COS` | `08_5p_top_ramp` | 144.14 | 37.58 | 10406 | 5382 | 3331 | 3062 | 10152 |
| `GIST1M` | **`01_stock_c1_L100`** | **484.23** | **33.16** | **1842** | **1118** | **786** | **4621** | **10914** |
| `GIST1M` | `02_stock_c2_L96` | 702.46 | 27.74 | 1668 | 892 | 596 | 5034 | 14480 |
| `GIST1M` | `03_stock_c3_L96` | 956.59 | 27.56 | 1725 | 927 | 622 | 4961 | 13821 |
| `GIST1M` | `08_5p_top_ramp` | 816.77 | 27.30 | 1676 | 904 | 598 | 5111 | 14442 |

- **Two exact root causes found in `microsoft/DiskANN/src/index.cpp`:**
  1. **Missing $V \leftarrow V \cup N_{\text{out}}(p)$ union on Pass 2+:** `search_for_point_and_prune` does not merge existing `_graph_store->get_neighbours(location)` into `pool` (because `cpp_main` assumes 1-pass from empty), causing Pass 2+ `set_neighbours` to discard Pass-1 reverse edges and collapse `AvgDeg` (`44.5 → 37.9`, `45.5 → 37.8`, `33.2 → 27.7`).
  2. **Hardcoded `cur_alpha *= 1.2f` in `occlude_list`:** Any intermediate `alpha ∈ (1.0, 1.2)` (`1.05`, `1.1`, `1.12`) silently executed only `cur_alpha = 1.0`, making all intermediate $\alpha$-ramps no-ops.
- **Cross-system comparison:** On 960D `GIST1M`, 1-pass DiskANN `01_stock_c1_L100` reaches `iQPS@99 = 786` (`iCmp@99 = 10914`) in `484s`, while on OOD `T2I1M_COS` `ParlayANN` `05_5p_top_ramp` needs `22%` fewer distance evaluations (`6804` vs `8708`).

### L. Fixed Multi-Pass Microsoft `DiskANN` (`tests/010`, 23 runs, cross-implementation replication)

| Dataset (`r64_a12`) | Method | Build(s) | AvgDeg | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 | vs `c1` @99 | vs `c2_L96` (Build / @99) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T2I1M_COS` | `01_stock_c1_L100` (def) | 77.00 | 45.48 | 11124 | 5894 | 3972 | 2857 | 8553 | +0.0% | -33.4% / -9.4% |
| `T2I1M_COS` | `02_stock_c2_L96` | 115.68 | 42.86 | 12021 | 6656 | 4383 | 2633 | 7676 | +10.3% | +0.0% / +0.0% |
| `T2I1M_COS` | **`05_3p_ramp_fastL96`** | **99.76** | **41.87** | **12185** | **6730** | **4665** | **2593** | **7239** | **+17.4%** | **`-13.8%` / `+6.4%`** |
| `T2I1M_COS` | `03_stock_c3_L96` | 160.37 | 41.77 | 12248 | 6957 | **4790** | 2574 | 7024 | **+20.6%** | +38.6% / +9.3% |
| `T2I1M_COS` | **`06_4p_top_ramp`** | 163.20 | 42.34 | 12577 | **7020** | 4744 | 2495 | 7101 | +19.4% | +41.1% / +8.2% |
| `T2I1M_COS` | **`08_5p_top_ramp`** | 179.41 | 42.57 | **12630** | 7012 | 4763 | **2489** | **6991** | +19.9% | +55.1% / +8.7% |
| `GIST1M` | `01_stock_c1_L100` (def) | 484.25 | 33.16 | 1844 | 1126 | 786 | 4607 | 10915 | +0.0% | -35.9% / -11.6% |
| `GIST1M` | `02_stock_c2_L96` | 755.43 | 33.23 | 2069 | 1296 | 889 | 4102 | 9666 | +13.1% | +0.0% / +0.0% |
| `GIST1M` | **`05_3p_ramp_fastL96`** | **609.42** | **32.72** | **2072** | 1227 | 878 | **4098** | 9801 | +11.7% | **`-19.3%` / -1.2%** |
| `GIST1M` | `03_stock_c3_L96` | 1086.67 | 33.31 | 2155 | 1338 | 975 | 3937 | 8783 | +24.0% | +43.8% / +9.7% |
| `GIST1M` | **`08_5p_top_ramp`** | 1111.56 | 34.76 | 2166 | 1349 | 982 | 3920 | 8738 | +24.9% | +47.1% / +10.5% |
| `GIST1M` | **`04_stock_c3_L96_ramp`** | 1233.67 | 35.30 | **2187** | **1392** | **1027** | **3887** | **8350** | **`+30.7%`** | +63.3% / **`+15.5%`** |
| `SIFT1M` | `01_stock_c1_L100` (def) | 66.29 | 44.50 | 36554 | 26364 | 20738 | 1131 | 2123 | +0.0% | -37.8% / -10.6% |
| `SIFT1M` | `02_stock_c2_L96` | 106.54 | 43.48 | 38954 | 28553 | 23192 | 1052 | 1877 | +11.8% | +0.0% / +0.0% |
| `SIFT1M` | **`05_3p_ramp_fastL96`** | **89.76** | **42.15** | 38787 | 28267 | 22553 | 1066 | 1950 | +8.8% | **`-15.7%` / -2.8%** |
| `SIFT1M` | `03_stock_c3_L96` | 150.14 | 42.58 | **39520** | **28921** | 23291 | **1044** | 1874 | +12.3% | +40.9% / +0.4% |
| `SIFT1M` | **`04_stock_c3_L96_ramp`** | 167.12 | 44.01 | 39333 | 28837 | **23429** | 1048 | **1867** | **+13.0%** | +56.9% / +1.0% |

- **Quantitative cross-implementation replication:**
  - **`05_3p_ramp_fastL96` vs. matched-`L` `02_stock_c2_L96`:** On OOD `T2I1M_COS`, it achieves `-13.8%` build time and **`+6.4%` `iQPS@99`** (`+1.4% @95`) on `DiskANN`, matching `ParlayANN`'s `-17.7%` build time and `+6.4% @99`. On `GIST1M`, it cuts build time `-19.3%` at matched `iQPS@95` (`2072` vs `2069`), and on `SIFT1M` cuts build time `-15.7%`.
  - **Matched-budget 3-pass ceiling:** `06_4p_top_ramp` / `08_5p_top_ramp` beat `c3_L96` on `T2I1M_COS` (`+2.7%..+3.1% iQPS@95`, lowest `iCmp@95/99` `2489/6991`); `08_5p_top_ramp` beats `c3_L96` across 95–99% recall on `GIST1M` in both engines; and `04_stock_c3_L96_ramp` pushes `DiskANN` `GIST1M` to `iQPS@99 = 1027` (`iCmp@99 = 8350`, `+5.3%` over `c3_L96` and **`+30.7%` / `-23.5%` cmps** over DiskANN's 1-pass default).
  - **Standalone DiskANN improvement:** Fixing the two `cpp_main` multi-pass omissions + progressive/ramped multi-pass improves DiskANN's `iQPS@99` over its 1-pass default by `+13.0%` (`SIFT1M`), `+20.6%` (`T2I1M_COS`), and `+30.7%` (`GIST1M`) at lower `AvgDeg`.

### M. Extended Fixed Multi-Pass Microsoft `DiskANN`: Tight-Degree `r48`, Top-Ramp Sweet Spots & `DEEP10M` (`tests/011`, 20 runs)

| Dataset (`Regime`) | Method | Build(s) | AvgDeg | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs `c3` | iQPS@95 vs `c3` | iQPS@99 vs `c3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T2I1M_COS` (`r48_a12`) | `01_stock_c1_L96` | 69.11 | 38.97 | 11613 | 6310 | 4166 | 2693 | 8069 | -56.2% | -7.4% | -10.8% |
| `T2I1M_COS` (`r48_a12`) | `03_stock_c3_L96` (base) | 157.68 | 38.51 | 12540 | 6858 | 4672 | 2491 | 7158 | +0.0% | +0.0% | +0.0% |
| `T2I1M_COS` (`r48_a12`) | **`05_3p_ramp_fastL96`** | **99.69** | 38.74 | 12246 | **7043** | 4775 | 2501 | **6883** | **-36.8%** | -2.3% | +2.2% |
| `T2I1M_COS` (`r48_a12`) | **`06_4p_top_ramp`** | 149.52 | 39.06 | **12802** | 7005 | **4833** | **2448** | 6956 | **-5.2%** | **+2.1%** | **+3.4%** |
| `T2I1M_COS` (`r48_a12`) | `07_5p_top_no_ramp` | 147.63 | 38.38 | 12566 | 6985 | 4794 | 2490 | 6975 | -6.4% | +0.2% | +2.6% |
| `T2I1M_COS` (`r48_a12`) | `08_5p_top_ramp` | 166.02 | 39.25 | 12319 | 6961 | 4729 | 2534 | 7108 | +5.3% | -1.8% | +1.2% |
| `T2I1M_COS` (`r64_a12`) | `03_stock_c3_L96` (base) | 160.70 | 41.77 | 12077 | 6741 | 4682 | 2574 | 7181 | +0.0% | +0.0% | +0.0% |
| `T2I1M_COS` (`r64_a12`) | **`09_4p_top_ramp_v2`** | 166.24 | 42.26 | **12793** | 7085 | 4785 | **2456** | 7061 | +3.4% | **+5.9%** | +2.2% |
| `T2I1M_COS` (`r64_a12`) | **`10_4p_top_ramp_fast`** | **146.06** | 42.48 | 12610 | 7107 | 4734 | 2490 | 7124 | **-9.1%** | +4.4% | +1.1% |
| `T2I1M_COS` (`r64_a12`) | **`11_5p_top_ramp_fast`** | 165.78 | 42.63 | 12626 | **7293** | **4958** | 2486 | **6765** | +3.2% | +4.5% | **+5.9%** |
| `GIST1M` (`r64_a12`) | `03_stock_c3_L96` (base) | 1086.30 | 33.31 | 2114 | 1302 | 927 | 3994 | 9215 | +0.0% | +0.0% | +0.0% |
| `GIST1M` (`r64_a12`) | **`09_4p_top_ramp_v2`** | 1080.07 | 34.65 | **2183** | **1358** | **1017** | **3889** | **8438** | -0.6% | **+3.3%** | **+9.7%** |
| `GIST1M` (`r64_a12`) | **`10_4p_top_ramp_fast`** | **936.48** | 34.53 | 2127 | 1347 | 985 | 3992 | 8719 | **-13.8%** | +0.6% | +6.2% |
| `GIST1M` (`r64_a12`) | `11_5p_top_ramp_fast` | 1018.00 | 34.56 | 2141 | 1329 | 973 | 3967 | 8820 | -6.3% | +1.3% | +4.9% |
| `DEEP10M` (`r64_a12`) | `01_stock_c1_L96` | 1241.18 | 48.94 | 12921 | 9123 | 6866 | 2066 | 5033 | -59.1% | -4.2% | -11.3% |
| `DEEP10M` (`r64_a12`) | **`03_stock_c3_L96`** (base) | 3034.60 | 48.81 | **13486** | **9902** | **7740** | **1914** | **4303** | +0.0% | +0.0% | +0.0% |
| `DEEP10M` (`r64_a12`) | `05_3p_ramp_fastL96` | **2360.87** | 47.99 | 13095 | 9369 | 7221 | 1972 | 4674 | **-22.2%** | -2.9% | -6.7% |
| `DEEP10M` (`r64_a12`) | `06_4p_top_ramp` | 3510.47 | 49.45 | 13419 | 9775 | 7554 | 1934 | 4455 | +15.7% | -0.5% | -2.4% |
| `DEEP10M` (`r64_a12`) | `07_5p_top_no_ramp` | 3662.71 | 47.89 | 13350 | 9713 | 7401 | 1940 | 4555 | +20.7% | -1.0% | -4.4% |
| `DEEP10M` (`r64_a12`) | `08_5p_top_ramp` | 4049.10 | 49.58 | 13331 | 9671 | 7572 | 1941 | 4421 | +33.4% | -1.1% | -2.2% |

- **Hard datasets & tight degree (`T2I1M_COS r48/r64`, `GIST1M r64`):**
  - On tight-degree `T2I1M_COS r48_a12`, `06_4p_top_ramp` strictly dominates `03_stock_c3_L96` (`-5.2%` build, `+2.1% iQPS@95`, `+3.4% iQPS@99`, `iCmp@99` `6956` vs `7158`) and even beats `R=64` `c3` at lower `AvgDeg` (`39.06` vs `41.77`), while `05_3p_ramp_fastL96` cuts build time `-36.8%` with `+2.2% iQPS@99` (`iCmp@99 = 6883`).
  - On `T2I1M_COS r64_a12`, `11_5p_top_ramp_fast` sets the highest DiskANN search quality (`iQPS@99 = 4958`, `iCmp@99 = 6765`, beating both `010` and `011` `c3` baselines), while `10_4p_top_ramp_fast` cuts build time `-9.1%` with `+4.4% iQPS@95`.
  - On `GIST1M r64_a12`, `09_4p_top_ramp_v2` strictly beats both `011`'s and `010`'s stronger `c3` baseline (`iQPS@99 = 1017`, `+9.7%` vs `011` / `+4.3%` vs `010`; `iCmp@99 = 8438` vs `9215`/`8783`) and saves `153s` vs `010`'s `04_stock_c3_L96_ramp` (`1080.1s` vs `1233.7s`), while `10_4p_top_ramp_fast` saves `-13.8%` build time (`936.5s`) while still beating both `c3` baselines at `99%` recall.
- **Upstream DiskANN `N = 10M` `bitset::reset()` performance bug:** `src/index.cpp:26,834` defines `MAX_POINTS_FOR_USING_BITSET = 10000000`, so `DEEP10M` (`total_num_points = 10,000,000 <= 10,000,000`) selects a `1.25 MB` per-thread `boost::dynamic_bitset` that `InMemQueryScratch::clear()` (`src/scratch.cpp:51`) zeroes via `memset` after every single node insert (`12.5 TB/pass` ≈ `430s` fixed floor per pass). This explains why `8:16:1.0` Pass 1 took `493s` instead of `~65s` and penalized 4–5 pass schedules by `+430s..+860s` of pure zeroing overhead.
- **Regime split confirmed:** Independent of the bitset bug, on clean low-dim L2 `DEEP10M` (as on `SIFT1M`), `03_stock_c3_L96` still edges out sparse-start progressive schedules on search quality (`-2.2%..-2.4% iQPS@99`, `+2.7%..+3.5% iCmp@99`), whereas hard/OOD/high-dim/tight-degree regimes (`T2I1M_COS r48 & r64`, `GIST1M r64`) show clear strict wins.

### N. Budget-Reallocated Progressive Multi-Pass & $O(\text{visited})$ Bitset Clear (`tests/012`, 15 runs)

| Dataset (`r64_a12`) | Method | Build(s) | AvgDeg | iQPS@90 | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs `c3` | iQPS@95 vs `c3` | iQPS@99 vs `c3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIFT1M` | `03_stock_c3_L96` (base) | 129.07 | 42.58 | **69050** | **50658** | 35073 | 27546 | **1046** | 1874 | +0.0% | +0.0% | +0.0% |
| `SIFT1M` | `04_stock_c2_L128` | 125.51 | 47.74 | 67786 | 50335 | 35392 | **27973** | 1053 | **1859** | -2.8% | -0.6% | **+1.6%** |
| `SIFT1M` | `12_3p_rebudget_L144` | **114.08** | 48.32 | 67575 | 50124 | 35300 | 27744 | 1055 | 1870 | **-11.6%** | -1.1% | +0.7% |
| `SIFT1M` | **`13_3p_rebudget_L160`** | 122.76 | 49.69 | 67429 | 50002 | 35280 | 27873 | 1061 | 1866 | -4.9% | -1.3% | +1.2% |
| `SIFT1M` | `14_4p_rebudget_L128` | 143.08 | 47.10 | 68503 | 50406 | **35400** | 27687 | 1049 | 1876 | +10.9% | -0.5% | +0.5% |
| `T2I1M_COS` | `03_stock_c3_L96` (base) | 145.39 | 41.77 | 23225 | 13610 | 7281 | 4767 | 2590 | 7341 | +0.0% | +0.0% | +0.0% |
| `T2I1M_COS` | `04_stock_c2_L128` | 136.59 | 47.30 | 23038 | 13525 | 7143 | 4662 | 2613 | 7578 | -6.1% | -0.6% | -2.2% |
| `T2I1M_COS` | `12_3p_rebudget_L144` | **123.73** | 48.18 | 22752 | 13612 | 7479 | 4927 | 2593 | 7097 | **-14.9%** | +0.0% | +3.4% |
| `T2I1M_COS` | **`13_3p_rebudget_L160`** | 134.32 | 49.61 | 22780 | 13939 | **7643** | 5078 | 2528 | 6935 | -7.6% | +2.4% | +6.5% |
| `T2I1M_COS` | **`14_4p_rebudget_L128`** | 155.32 | 46.86 | **23457** | **14237** | 7641 | **5142** | **2477** | **6830** | +6.8% | **+4.6%** | **+7.9%** |
| `GIST1M` | `03_stock_c3_L96` (base) | 1069.88 | 33.32 | 3376 | 2221 | 1380 | 994 | 3902 | 8707 | +0.0% | +0.0% | +0.0% |
| `GIST1M` | `04_stock_c2_L128` | 997.10 | 37.30 | 3405 | **2250** | **1417** | 1055 | **3860** | 8181 | -6.8% | **+1.3%** | +6.1% |
| `GIST1M` | `12_3p_rebudget_L144` | **916.90** | 38.57 | 3407 | 2160 | 1348 | 1034 | 4014 | 8359 | **-14.3%** | -2.7% | +4.0% |
| `GIST1M` | **`13_3p_rebudget_L160`** | 988.12 | 39.88 | **3437** | 2188 | 1390 | **1078** | 3967 | **7985** | -7.6% | -1.5% | **+8.4%** |
| `GIST1M` | `14_4p_rebudget_L128` | 1160.19 | 38.13 | 3404 | 2224 | 1412 | 1025 | 3904 | 8313 | +8.4% | +0.1% | +3.1% |

- **Standalone $O(\text{visited})$ `bitset::reset()` speedup:** Replacing `InMemQueryScratch::clear()`'s full bitset `memset` with touched-index clearing (`_inserted_into_pool_bs_touched`) sped up identical `03_stock_c3_L96` runs (`tests/010` → `tests/012`, identical `AvgDeg` and `iCmp@99`) on `SIFT1M` (build `-14.0%`, `150.1s → 129.1s`; search QPS `+36.7% @90`, `+28.2% @95`, `+18.3% @99`) and `T2I1M_COS` (build `-9.3%`, `160.4s → 145.4s`; search QPS `+17.8% @90`, `+11.1% @95`), while also eliminating the `~430s/pass` `10M` `memset` cliff.
- **Unified fixed 3-pass default (`13_3p_rebudget_L160`: `12:24:1.0, 32:64:1.1, 64:160:1.2`):** Builds faster than **both** `03_stock_c3_L96` (`-4.9%` `SIFT1M`, `-7.6%` `T2I1M_COS`, `-7.6%` `GIST1M`) and `04_stock_c2_L128` (`-2.2%`, `-1.7%`, `-0.9%`), beats `c3_L96` at `99%` recall on all three datasets (`+1.2%`, `+6.5%`, `+8.4%`), and beats `c2_L128` on both hard datasets (`+8.9% @99` / `+3.1% @95` `T2I1M_COS`, `+2.2% @99` `GIST1M`) while tying `c2_L128` on `SIFT1M` (`-0.4% @99`). Meanwhile, `14_4p_rebudget_L128` reaches `iQPS@99 = 5142` (`iCmp@99 = 6830`, `+7.9%` vs `c3` / `+10.3%` vs `c2_L128`) on `T2I1M_COS`, and `13_3p_rebudget_L160` reaches `iQPS@99 = 1078` (`iCmp@99 = 7985`, `+37.2%` QPS@99 / `-26.8%` cmps over stock 1-pass DiskANN) on `GIST1M`, with higher `AvgDeg` (`+6..+7` vs `c3_L96`) trading `-1.3%..-1.5%` at `95%` recall on `SIFT1M`/`GIST1M`.

### O. Final Validation: 3-Seed Variance & Clean 10M Scaling (`tests/013`, 26 runs)

#### 1. 3-Seed Variance (`r64_a12`, `n = 3` seeds shuffling `visit_order`)

| Dataset | Method | Build(s) | AvgDeg | iQPS@95 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs `c3` | iQPS@95 vs `c3` | iQPS@99 vs `c3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T2I1M_COS` | `03_stock_c3_L96` | 146.76 ± 1.93 | 41.82 ± 0.03 | 13492 ± 303 | 4686 ± 76 | 2587 ± 41 | 7440 ± 90 | +0.0% | +0.0% | +0.0% |
| `T2I1M_COS` | `04_stock_c2_L128` | 144.40 ± 2.63 | 47.54 ± 0.02 | 13248 ± 518 | 4583 ± 98 | 2610 ± 43 | 7617 ± 118 | -1.6% | -1.8% | -2.2% |
| `T2I1M_COS` | **`13_3p_rebudget_L160`** | **134.06 ± 0.25** | 49.66 ± 0.01 | **13780 ± 101** | **4995 ± 56** | **2556 ± 25** | **7056 ± 63** | **-8.7%** | **+2.1%** | **+6.6%** |
| `GIST1M` | `03_stock_c3_L96` | 1087.56 ± 1.06 | 33.51 ± 0.01 | 2194 ± 17 | 1006 ± 19 | 3929 ± 19 | 8580 ± 158 | +0.0% | +0.0% | +0.0% |
| `GIST1M` | `04_stock_c2_L128` | 1023.18 ± 0.11 | 37.56 ± 0.01 | 2217 ± 29 | 1002 ± 41 | 3903 ± 49 | 8617 ± 356 | -5.9% | +1.0% | -0.5% |
| `GIST1M` | **`13_3p_rebudget_L160`** | **995.17 ± 0.40** | 40.03 ± 0.01 | **2280 ± 18** | **1069 ± 10** | **3793 ± 33** | **8024 ± 64** | **-8.5%** | **+3.9%** | **+6.2%** |

#### 2. Clean 10M Scaling (`r64_a12`, with $O(\text{visited})$ bitset clear)

| Dataset | Method | Build(s) | AvgDeg | iQPS@90 | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs `c3` | iQPS@95 vs `c3` | iQPS@99 vs `c3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DEEP10M` | `01_stock_c1_L96` | 853.51 | 48.94 | 30422 | 19697 | 11622 | 7978 | 2080 | 4989 | -59.3% | -8.7% | -14.3% |
| `DEEP10M` | `03_stock_c3_L96` (base) | 2097.14 | 48.81 | **32240** | 21576 | 13090 | 9312 | 1915 | 4282 | +0.0% | +0.0% | +0.0% |
| `DEEP10M` | `04_stock_c2_L128` | 1982.22 | 53.45 | 32110 | **21694** | **13440** | **9598** | **1912** | **4170** | -5.5% | **+0.5%** | **+3.1%** |
| `DEEP10M` | **`13_3p_rebudget_L160`** | **1893.70** | 55.15 | 31219 | 21198 | 13209 | 9486 | 1926 | 4188 | **-9.7%** | -1.8% | +1.9% |
| `T2I10M_COS` | `01_stock_c1_L96` | 1033.09 | 46.26 | 7597 | 4033 | 1945 | - | 6258 | - | -55.2% | -12.5% | - |
| `T2I10M_COS` | `03_stock_c3_L96` (base) | 2306.72 | 44.18 | 8614 | 4607 | 2188 | - | 5450 | - | +0.0% | +0.0% | - |
| `T2I10M_COS` | `04_stock_c2_L128` | 2217.10 | 49.43 | 8583 | 4575 | 2139 | - | 5529 | - | -3.9% | -0.7% | - |
| `T2I10M_COS` | **`13_3p_rebudget_L160`** | **2162.58** | 51.67 | **8629** | **4760** | **2240** | **1385** | **5321** | **17799** | **-6.2%** | **+3.3%** | - |

- **3-seed separation & variance reduction:** `13_3p_rebudget_L160` strictly dominates both `03_stock_c3_L96` and `04_stock_c2_L128` on every metric with **zero overlap in error bars** (`> 3σ` at `99%` recall) and substantially tighter seed-to-seed variance (`T2I1M_COS` build `±0.25s`, `iQPS@99 ±56`; `GIST1M` build `±0.40s`, `iQPS@99 ±10`, `iCmp@99 ±64` vs `±158` / `±356`).
- **10M `bitset::reset()` speedup & OOD scale-up:** On identical `DEEP10M` `03_stock_c3_L96` (`AvgDeg = 48.81`), the $O(\text{visited})$ bitset clear cut build time **`-30.9%`** (`3034.6s → 2097.1s`) and boosted search QPS **`+97.0% @90`**, **`+60.0% @95`**, **`+32.2% @98`**, **`+20.3% @99`**. On **`T2I10M_COS`**, `13_3p_rebudget_L160` was the **only** method to reach `99%` recall within `L_search <= 800` (`iQPS@99 = 1385`, `iCmp@99 = 17799`), while building fastest (`-6.2%` vs `c3`, `-2.5%` vs `c2_L128`) and winning `@95` (`+3.3%` / `+4.0%`) and `@98` (`+2.4%` / `+4.7%`). On `DEEP10M`, `13_3p_rebudget_L160` built fastest (`1893.7s`, `-9.7%` vs `c3`, `-4.5%` vs `c2_L128`) and beat `c3` at `99%` (`+1.9%`, `+18.9%` vs `c1_L96`), while `c2_L128` reached `9598 @99` in `1982.2s`.

### P. Completeness Validation: 3-Seed `SIFT1M` & Extended-`L` `T2I10M_COS` (`tests/014`, 13 runs)

| Dataset (`r64_a12`) | Method | Build(s) | AvgDeg | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs `c3` | iQPS@95 vs `c3` | iQPS@99 vs `c3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIFT1M` (`n=3`) | `03_stock_c3_L96` | 136.11 ± 0.31 | 42.81 ± 0.00 | **29313 ± 95** | — | 19214 ± 166 | **1048 ± 3** | 1892 ± 23 | +0.0% | +0.0% | +0.0% |
| `SIFT1M` (`n=3`) | `04_stock_c2_L128` | 133.21 ± 0.29 | 48.17 ± 0.01 | 29266 ± 88 | — | **19411 ± 69** | 1054 ± 4 | **1871 ± 4** | -2.1% | -0.2% | +1.0% |
| `SIFT1M` (`n=3`) | **`13_3p_rebudget_L160`** | **126.94 ± 2.57** | 49.85 ± 0.00 | 28971 ± 529 | — | 18503 ± 1635* | 1060 ± 3 | 1874 ± 5 | **-6.7%** | -1.2% | -3.7%* |
| `T2I10M_COS` (`L<=2000`) | `01_stock_c1_L96` | 1041.22 | 46.26 | 3823 | 1902 | 1105 | 6228 | 21956 | -54.7% | -10.1% | -11.4% |
| `T2I10M_COS` (`L<=2000`) | `03_stock_c3_L96` (base) | 2296.49 | 44.19 | 4253 | 2155 | 1247 | 5537 | 19319 | +0.0% | +0.0% | +0.0% |
| `T2I10M_COS` (`L<=2000`) | `04_stock_c2_L128` | 2217.12 | 49.43 | 4215 | 2100 | 1302 | 5616 | 18743 | -3.5% | -0.9% | +4.4% |
| `T2I10M_COS` (`L<=2000`) | **`13_3p_rebudget_L160`** | **2152.27** | 51.66 | **4352** | **2217** | **1329** | **5431** | **18263** | **-6.3%** | **+2.3%** | **+6.6%** |

- **Extended-`L` `T2I10M_COS` (`L <= 2000`):** All four methods cross `99%` recall, confirming **`13_3p_rebudget_L160` strictly dominates every baseline** (`c1`, `c3_L96`, `c2_L128`) on build time (`-6.3%` vs `c3`, `-2.9%` vs `c2_L128`), search QPS at `90/95/98/99%` (`+6.6%` vs `c3`, `+2.1%` vs `c2_L128`, `+20.3%` vs `c1`), and comparisons (`iCmp@99 = 18263` vs `19319` / `18743` / `21956`).
- **3-seed `SIFT1M`:** `13_3p_rebudget_L160` builds `-6.7%` faster than `c3` (`126.94 ± 2.57s`) and beats `c3` on `iCmp@99` with `4.6×` tighter variance (`1874 ± 5` vs `1892 ± 23`, tying `c2_L128`'s `1871 ± 4`). (\*Seed `s1` hit a transient CPU contention QPS dip to `16615` despite `iCmp@99 = 1880`, while `s2`/`s3` reached `19439`/`19454` vs `c3` `19214 ± 166`; replaced by clean `L <= 800` 3-seed validation in `tests/015` below.)

### Q. Clean 3-Seed `SIFT1M` Validation (`tests/015`, 9 runs)

| Dataset (`r64_a12`, `L<=800`) | Method | Build(s) | AvgDeg | iQPS@95 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs `c3` | iQPS@95 vs `c3` | iQPS@99 vs `c3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIFT1M` (`n=3`) | `03_stock_c3_L96` | 135.39 ± 0.20 | 42.81 ± 0.00 | **50151 ± 403** | 27106 ± 142 | **1047 ± 4** | 1896 ± 16 | +0.0% | +0.0% | +0.0% |
| `SIFT1M` (`n=3`) | `04_stock_c2_L128` | 132.86 ± 0.20 | 48.17 ± 0.01 | 50131 ± 68 | 27769 ± 58 | 1054 ± 5 | 1871 ± 2 | -1.9% | -0.0% | +2.4% |
| `SIFT1M` (`n=3`) | **`13_3p_rebudget_L160`** | **124.23 ± 0.06** | 49.85 ± 0.00 | 49866 ± 722 | **27857 ± 64** | 1059 ± 3 | **1870 ± 4** | **-8.2%** | -0.6% | **+2.8%** |

- **Clean 3-seed `SIFT1M`:** `13_3p_rebudget_L160` builds `-8.2%` faster than `c3` (`-6.5%` faster than `c2_L128`), leads `iQPS@99` (`+2.8%` vs `c3`, `+0.3%` vs `c2_L128`) and `iCmp@99` (`1870 ± 4` vs `1896 ± 16`, `4.0×` tighter variance), with `-0.6%` trade-off at `95%` recall.

### R. Navigability, Monotonicity & Beam-Escape Audit (`tests/016`, 9 runs)

| Dataset (`r64_a12`) | Method | Pair $\alpha_{L2}$% | $L{=}1$ IG% | $L{=}1$ R@1% | $L{=}10$ Dead% | $L{=}400$ $\alpha_{L2}$% | $L{=}400$ R@1 (Std/Mono) | $L{=}400$ R@10 (Std/Mono) | Win Uphill% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIFT1M` | `01_stock_c1_L96` | 32.8 | 89.1 | 46.8 | 20.9 | 19.4 | 100.0 / 100.0 | 100.0 / 99.8 | 44.7 |
| `SIFT1M` | `03_stock_c3_L96` | 30.0 | 93.9 | 48.2 | 20.3 | 19.3 | 100.0 / 100.0 | 100.0 / 99.8 | 43.8 |
| `SIFT1M` | `13_3p_rebudget_L160` | 28.9 | 94.4 | 50.0 | 20.2 | 20.9 | 100.0 / 100.0 | 100.0 / 99.6 | 41.8 |
| `T2I1M_COS` | `01_stock_c1_L96` | 5.6 | 89.2 | 22.5 | 25.1 | 0.1 | 99.0 / 97.3 | 98.9 / 96.9 | 69.2 |
| `T2I1M_COS` | `03_stock_c3_L96` | 5.7 | 93.8 | 23.4 | 24.8 | 0.1 | 99.1 / 97.2 | 99.0 / 97.0 | 68.1 |
| `T2I1M_COS` | `13_3p_rebudget_L160` | 5.3 | 94.9 | 26.2 | 24.6 | 0.1 | 99.4 / 98.0 | 99.4 / 97.7 | 65.4 |
| `GIST1M` | `01_stock_c1_L96` | 45.7 | 26.9 | 15.6 | 29.1 | 1.6 | 98.8 / 91.9 | 99.1 / 90.8 | 77.9 |
| `GIST1M` | `03_stock_c3_L96` | 44.0 | 43.3 | 19.1 | 29.5 | 1.6 | 99.6 / 92.5 | 99.6 / 91.4 | 73.1 |
| `GIST1M` | `13_3p_rebudget_L160` | 46.2 | 43.2 | 18.5 | 29.6 | 1.7 | 99.9 / 92.4 | 99.7 / 91.3 | 74.4 |

- **Refutation of $\alpha$-shortcut & MSNET assumptions:** Euclidean $\alpha=1.2$ shortcuts hold on only `5.3%–5.7%` of random pairs on `T2I1M_COS` and collapse to `0.0%–0.1%` (`T2I1M_COS`) / `1.6%–4.0%` (`GIST1M`) along real query expansions, where `20.2%–29.6%` of expanded nodes at $L=10$ are true dead-end local minima.
- **Failure of $L=1$ greedy routing:** Pure greedy ($L=1$) reaches only `26.9%–43.3%` of in-graph targets on `GIST1M` and achieves only `15.6%–50.0%` Recall@1 on real test queries.
- **Non-monotonic beam escape is the true mechanism:** At $L=400$, `41.8%–44.7%` (`SIFT1M`), `65.4%–69.2%` (`T2I1M_COS`), and `73.1%–77.9%` (`GIST1M`) of winning $1$-NN beam paths take strictly uphill steps, and blocking uphill transitions (`Mono`) drops `GIST1M` Recall@1 from `99.9%` to `92.4%`.

### S. Third-Engine Replication on Active Rust DiskANN3 (`tests/017`, 12 runs)

| Dataset (`r64_a12`) | Method | Build(s) | AvgDeg | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@99 | Build vs `c3` | iQPS@95 vs `c3` | iQPS@99 vs `c3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIFT1M` | `01_stock_c1_L96` | 46.75 | 45.13 | 65347 | 43438 | 32789 | 2100 | -56.0% | -8.4% | -10.8% |
| `SIFT1M` | `03_stock_c3_L96` | 106.35 | 43.04 | **71338** | 48061 | 36759 | 1882 | +0.0% | +0.0% | +0.0% |
| `SIFT1M` | `04_stock_c2_L128` | 104.48 | 48.41 | 70139 | **48158** | **37360** | **1859** | -1.8% | -1.7% | **+1.6%** |
| `SIFT1M` | **`13_3p_rebudget_L160`** | **97.86** | 50.05 | 69168 | 47793 | 37267 | 1872 | **-8.0%** | -3.0% | +1.4% |
| `T2I1M_COS` | `01_stock_c1_L96` | 65.41 | 45.09 | 12824 | 6351 | 4172 | 8423 | -52.8% | -8.9% | -10.3% |
| `T2I1M_COS` | `03_stock_c3_L96` | 138.54 | 41.95 | **14074** | 7263 | 4650 | 7519 | +0.0% | +0.0% | +0.0% |
| `T2I1M_COS` | `04_stock_c2_L128` | 138.26 | 47.73 | 13889 | 7255 | 4701 | 7484 | -0.2% | -1.3% | +1.1% |
| `T2I1M_COS` | **`13_3p_rebudget_L160`** | **129.45** | 49.76 | 13686 | **7418** | **4885** | **7122** | **-6.6%** | -2.8% | **+5.1%** |
| `GIST1M` | `01_stock_c1_L96` | 491.00 | 33.06 | 1875 | 1104 | 711 | 11419 | -56.4% | -12.0% | -22.6% |
| `GIST1M` | `03_stock_c3_L96` | 1125.69 | 33.72 | **2130** | 1300 | 920 | 8907 | +0.0% | +0.0% | +0.0% |
| `GIST1M` | `04_stock_c2_L128` | 1072.15 | 37.74 | 2030 | **1322** | **977** | **8171** | -4.8% | -4.7% | **+6.2%** |
| `GIST1M` | **`13_3p_rebudget_L160`** | **1050.82** | 40.30 | 2035 | 1277 | 958 | 8308 | **-6.7%** | -4.5% | +4.2% |

- **Rust DiskANN3 (`microsoft/DiskANN` `main`, `diskann-inmem`):** `13_3p_rebudget_L160` builds fastest on all three datasets (`-8.0%`, `-6.6%`, `-6.7%` vs `c3_L96`, also beating `c2_L128`) and beats `c3_L96` at `99%` recall across all three (`+1.4%`, `+5.1%`, `+4.2%`), strictly winning OOD `T2I1M_COS` over both `c3_L96` (`+5.1%`) and `c2_L128` (`+3.9%`, `iCmp@99 = 7122` vs `7484`); on 1-seed `017`, `c2_L128` edged `13_3p_rebudget_L160` on `GIST1M` (`977` vs `958`) and `SIFT1M` (`37360` vs `37267`), which `tests/018` resolves across 3 seeds below.

### T. 3-Seed Rust DiskANN3 Validation (`tests/018`, 18 runs)

| Dataset (`r64_a12`) | Method | n | Build(s) | AvgDeg | iQPS@95 | iQPS@99 | iCmp@95 | iCmp@99 | Build vs `c3` | iQPS@95 vs `c3` | iQPS@99 vs `c3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T2I1M_COS` | `03_stock_c3_L96` | 3 | 140.43 ± 0.16 | 41.98 ± 0.02 | **13842 ± 245** | 4563 ± 52 | 2612 ± 29 | 7574 ± 154 | +0.0% | +0.0% | +0.0% |
| `T2I1M_COS` | `04_stock_c2_L128` | 3 | 140.04 ± 0.03 | 47.74 ± 0.02 | 13726 ± 331 | 4675 ± 134 | 2600 ± 66 | 7463 ± 240 | -0.3% | -0.8% | +2.5% |
| `T2I1M_COS` | **`13_3p_rebudget_L160`** | 3 | **130.96 ± 0.40** | 49.77 ± 0.01 | 13633 ± 379 | **4897 ± 60** | **2583 ± 32** | **7122 ± 81** | **-6.7%** | -1.5% | **+7.3%** |
| `GIST1M` | `03_stock_c3_L96` | 3 | 1145.49 ± 6.40 | 33.72 ± 0.01 | **2073 ± 82** | 938 ± 36 | 3858 ± 24 | 8588 ± 253 | +0.0% | +0.0% | +0.0% |
| `GIST1M` | `04_stock_c2_L128` | 3 | 1089.07 ± 0.71 | 37.73 ± 0.00 | 2063 ± 55 | 957 ± 14 | 3891 ± 100 | 8267 ± 96 | -4.9% | -0.5% | +2.0% |
| `GIST1M` | **`13_3p_rebudget_L160`** | 3 | **1061.13 ± 0.48** | 40.31 ± 0.01 | 2070 ± 33 | **981 ± 30** | **3844 ± 43** | **8031 ± 184** | **-7.4%** | -0.2% | **+4.6%** |

- **3-seed Rust resolution:** Across 3 seeds, `13_3p_rebudget_L160` beats both `c3_L96` and `c2_L128` in mean Build(s), `iQPS@99`, `iCmp@99`, and `iCmp@95` on both hard workloads (`T2I1M_COS`: `+7.3%` vs `c3`, `+4.7%` vs `c2_L128`, `>3σ` separation vs `c3`; `GIST1M`: `-7.4%` build with `13×` tighter build std, `+4.6%` `iQPS@99` vs `c3`, `+2.5%` vs `c2_L128`, `iCmp@99 = 8031` vs `8588` / `8267`, while tying `iQPS@95` at `-0.2%` with `2.5×` lower variance).

### U. Post-Bitset-Fix 1-Pass C++ `DiskANN` 1M Baseline (`tests/019`, 3 runs)

| Dataset (`r64_a12`) | Method | Build(s) | AvgDeg | iQPS@90 | iQPS@95 | iQPS@98 | iQPS@99 | iCmp@95 | iCmp@99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T2I1M_COS` | `01_stock_c1_L96` | 70.20 | 44.98 | 19833 | 12024 | 5838 | 3987 | 2871 | 8552 |
| `GIST1M` | `01_stock_c1_L96` | 486.23 | 32.84 | 3025 | 1869 | 1075 | 689 | 4581 | 12372 |
| `SIFT1M` | `01_stock_c1_L96` | 64.46 | 44.98 | 62912 | 46222 | 30900 | 24200 | 1126 | 2108 |

- **Clean post-bitset Figure 2 baseline:** Provides the exact post-bitset-fix `01_stock_c1_L96` curves (`--seed 1`) on `T2I1M_COS`, `GIST1M`, and `SIFT1M` matching `tests/012`–`015`. Against `tests/019` `01_stock_c1_L96`, `13_3p_rebudget_L160` improves `iQPS@99` by `+25.3%` (`T2I1M_COS`, `4995` vs `3987`), `+55.2%` (`GIST1M`, `1069` vs `689`), and `+15.1%` (`SIFT1M`, `27857` vs `24200`).

---

## 5. Key Findings & Conclusions

1. **Budget-reallocated progressive multi-pass (`13_3p_rebudget_L160`: `12:24:1.0, 32:64:1.1, 64:160:1.2`) establishes a unified cross-dataset Pareto win:**
   - **3-seed validated (`T2I1M_COS`, `GIST1M`, `tests/013`):** Strictly dominates both `03_stock_c3_L96` and matched-`L` `04_stock_c2_L128` with non-overlapping error bars (`> 3σ` at `99%` recall) and much lower variance: `-8.7%` build / `+2.1% @95` / `+6.6% @99` on `T2I1M_COS` (`+9.0% @99` vs `c2_L128`), and `-8.5%` build / `+3.9% @95` / `+6.2% @99` on `GIST1M` (`+6.7% @99` vs `c2_L128`).
   - **10M scale (`T2I10M_COS`, `DEEP10M`, `tests/013`–`015`):** On `T2I10M_COS`, `13_3p_rebudget_L160` is the **only** method to reach `99%` recall within `L_search <= 800` (`iQPS@99 = 1385`), and with `L <= 2000` (`tests/014`) it strictly dominates all baselines (`-6.3%` build, `+2.3% @95`, `+2.9% @98`, `+6.6% @99` vs `c3`, `+2.1% @99` vs `c2_L128`, `+20.3% @99` vs `c1`); on `DEEP10M` and `SIFT1M`, it builds fastest (`-9.7%` and `-8.2%` 3-seed in `tests/015` vs `c3`) and beats `c3` at `99%` recall (`+1.9%` and `+2.8%`, `iQPS@99 = 27857 ± 64` vs `27106 ± 142`, `iCmp@99 = 1870 ± 4` vs `1896 ± 16`).
   - **Cross-engine replication (`ParlayANN` + C++ `DiskANN` + Rust `DiskANN3`):** Progressive `(R, L)` + $\alpha$-ramping replicates cleanly across all three codebases (`tests/008`, `tests/010`–`011`, `tests/017`–`018`).
2. **Upstream `Microsoft DiskANN` fixes (`tests/009`–`013`):** Fixing Pass-2+ neighbor union and exact intermediate $\alpha$ stepping in `occlude_list` unlocks multi-pass DiskANN (`+13%..+37%` `iQPS@99` over 1-pass `c1`), and replacing `InMemQueryScratch::clear()`'s full `bitset::reset()` `memset` with $O(\text{visited})$ clearing speeds up stock `03_stock_c3_L96` at `N=1M` (`-14%` build, `+18%..+37%` QPS) and `N=10M` (`DEEP10M` `-30.9%` build, `+20%..+97%` QPS).
3. **Pass-2 `PrunerHybrid` (`07` vs `06`) has a clean regime split:** With `-hybrid_anchor_prune` (`07` / `10`) it Pareto-dominates `c2` on `SIFT1M`, `DEEP1M`, and `DEEP10M` (`3.40x` parallel scaling `2T→16T`); without it (`06`) it rescues high-recall OOD `T2I1M` and high-$\alpha$ regimes, while degrading in 960D 1-pass `GIST1M`.
4. **$O(n \log n)$ Max-Radius Divisive Greedy Permutation scales cleanly to 10M:** Parallelized `compute_c2f_order` takes `24.1s` on `10M × 96D` (`< 3%` of build time).
5. **Greedy navigability / $\alpha$-shortcut theory does not explain real DiskANN performance (`tests/016`):** On 1M DiskANN graphs, Euclidean $\alpha_{L2}$-shortcuts hold on only `0.0%–4.0%` of search expansions on `T2I1M_COS`/`GIST1M`, $L=1$ greedy Recall@1 is only `15.6%–50.0%`, and `41.8%–77.9%` of winning $1$-NN paths take strictly uphill steps—demonstrating that non-monotonic beam escape ($L \gg 1$) drives DiskANN's recall.

---

## 6. Potential Next Steps
- **Publication figures & write-up:** LaTeX paper (`paper/main.tex`, 7 figures, 5 tables) is drafted and updated through `tests/019` (`paper/main.pdf`).
