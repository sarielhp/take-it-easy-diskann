# Experiment `003`: Optimal-$\alpha$ Global Pareto Frontier + `DEEP10M r48_a12` + Parallel Scaling

## Goals
1. **Part A — Optimal-$\alpha$ Global Pareto Sweep (`SIFT1M` & `DEEP1M`):**
   - `r32_a10` (`R=32, L=72, α=1.0`), `r32_a12` (`R=32, L=72, α=1.2`)
   - `r48_a10` (`R=48, L=88, α=1.0`), `r48_a12` (`R=48, L=88, α=1.2`)
   - Combined with `tests/001` & `tests/002` (`r64_a12`, `r48_a144`, `r32_a144`), this yields the complete global Pareto frontier across $R \in \{32, 48, 64\}$ and $\alpha_{\text{sq}} \in \{1.0, 1.2, 1.44\}$.
2. **Part B — `DEEP10M` Optimal-$\alpha$ Check (`r48_a12`: `R=48, L=88, α=1.2`):**
   - Reuses cached `gt.10M.ibin` in `/tmp/$USER/disk_ann/data/deep1b/` and tests `01_stock_c1`, `02_stock_c2`, `05_sparse_p1_r16_c2`, `06_sparse_p1_r16_hyb_p2`, and `07_sparse_p1_r16_hyb_ap_p2`.
3. **Part C — Parallel Build Scaling (`SIFT1M`, `r64_a12`, `PARLAY_NUM_THREADS ∈ {2, 4, 8, 16}`):**
   - Measures multi-core speedup of `01_stock_c1`, `02_stock_c2`, `04_sparse_p1_r12_c2`, and `07_sparse_p1_r16_hyb_ap_p2`.

## Run on `valis`

```bash
./tests/003/run_script
```
