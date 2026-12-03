# Experiment `002`: `DEEP10M` Scale + `hybrid_anchor_prune` + `early_R` & `R=32` Pareto Sweep

## Goals
1. **Part A (`SIFT1M` & `DEEP1M`, `r64_a12`):**
   - Sweep `early_R ∈ {8, 12, 16}` (`early_L = 2 * early_R`) for Sparse Pass 1 → Full Pass 2.
   - Test **`-hybrid_anchor_prune`** (Stage-1 angular anchors also Apollonius-prune Stage-2 candidates so `AvgDeg` stays `~47`, matching stock `02_stock_c2`), both standalone and with Sparse Pass 1 (`06_sparse_p1_r16_hyb_ap_p2`).
   - Test tighter angular candidate pool caps (`-hybrid_pool 48` and `64`) for faster 1-pass `PrunerHybrid` builds.
2. **Part B (`SIFT1M`, `r32_a144`):**
   - Complete the `R ∈ {32, 48, 64}` degree-matched Pareto curve at `R=32, L=72, α=1.44`.
3. **Part C (`DEEP10M`, `n = 10,000,000`, `96D`):**
   - 10M-scale validation in both `r64_a12` and `r48_a144` (using `/home/data/nn/deep1b/base.10M.fbin` directly without copying, and caching `gt.10M.ibin` in `/tmp/$USER/disk_ann/data/deep1b/`). Automatically skipped if `< 10M` vectors are present locally.
4. **Part D (Optional `GIST1M`, `960D`):**
   - Auto-detected if `gist` files exist under `data/gist/` or `/home/data/nn/gist/`; otherwise skipped gracefully.

## Run on `valis`

```bash
./tests/002/run_script
```
