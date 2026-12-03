# Experiment 014: Completeness Validation (3-Seed `SIFT1M` + Extended-`L` `T2I10M_COS`)

This lean completeness run (`13` runs total, ~2 hours on `valis` `16T`) reuses the cached `/home/tmp/$USER/disk_ann/data` datasets and `compute_groundtruth` binary:

1. **`SIFT1M r64_a12` (3 seeds × 3 methods = 9 runs, ~18 min):** `03_stock_c3_L96`, `04_stock_c2_L128`, `13_3p_rebudget_L160` across `--seed {1, 2, 3}`, completing Mean ± Std error bars for all three 1M datasets in Hero Table 3.
2. **`T2I10M_COS r64_a12` (4 runs, ~1.7h):** `01_stock_c1_L96`, `03_stock_c3_L96`, `04_stock_c2_L128`, `13_3p_rebudget_L160` with `SEARCH_LS` extended up to `2000` (`1000 1200 1600 2000`) so all four methods cross `99%` recall.

## Running

```bash
./tests/014/run_script
```

Smoke test (10k subset, single-threaded, no git commit):

```bash
./tests/014/run_script --smoke10k --no-commit --threads 1
```
