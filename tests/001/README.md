# Experiment `001`: Multi-Threaded `ParlayANN` 1M Validation (`PrunerHybrid` + Sparse Pass 1)

## Goals
1. Validate **Sparse Pass 1 → Full Pass 2** (`early_R=16/24, early_L=32/48, α=1.0` → full `R, L, α`) and **Sparse Pass 1 → `PrunerHybrid` Pass 2** at 1M scale (SIFT1M & DEEP1M).
2. Close the **degree-matched Pareto** question on `r64_a12`: compare `PrunerHybrid` (`AvgDeg ≈ 56`) against `03_stock_c2_R76` (`R=76`, matching `AvgDeg ≈ 56`) and sweep `k_ang ∈ {8, 16}`.
3. Run the **random-anchor control** (`-hybrid_rand_anchors`) to verify gains come from angular diversity rather than extra unpruned edges.
4. Benchmark **capped angular candidate pool** (`-hybrid_pool 128`) for faster 1-pass `PrunerHybrid` builds.

## Run on `valis`

```bash
./tests/001/run_script
```

Optional flags:
- `--smoke10k --no-commit`: fast single-threaded 10K sanity check
- `--threads N`: override thread count (default: `nproc` or `PARLAY_NUM_THREADS` if set)
- `--no-commit`: skip `git add tests/001/results && git commit`

All temporary downloads/builds/logs live in `/tmp/$USER/disk_ann/exp001/` (never inside the repo). Results and [summary.md](results/summary.md) are written to `tests/001/results/` and committed automatically.
