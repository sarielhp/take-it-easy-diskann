# Experiment 013: Final Validation (3-Seed Variance + Clean 10M Scaling)

This experiment validates our unified fixed 3-pass schedule (`13_3p_rebudget_L160`: `12:24:1.0,32:64:1.1,64:160:1.2`) on Microsoft DiskANN with both the $O(\text{visited})$ `bitset::reset()` fix and `--seed` `visit_order` shuffling (`26` runs total):

1. **`T2I1M_COS r64_a12` (3 seeds × 3 methods = 9 runs):** `03_stock_c3_L96`, `04_stock_c2_L128`, `13_3p_rebudget_L160` across `--seed {1, 2, 3}`, reporting both per-seed rows and Mean ± Std.
2. **`DEEP10M r64_a12` (4 runs, skipped cleanly if `base.10M.fbin` is absent):** `01_stock_c1_L96`, `03_stock_c3_L96`, `04_stock_c2_L128`, `13_3p_rebudget_L160` (now free of the ~430s/pass `bitset::reset()` `memset` cliff).
3. **`T2I10M_COS r64_a12` (4 runs):** `01_stock_c1_L96`, `03_stock_c3_L96`, `04_stock_c2_L128`, `13_3p_rebudget_L160` on 10M unit-normalized Text2Image vectors.
4. **`GIST1M r64_a12` (3 seeds × 3 methods = 9 runs):** `03_stock_c3_L96`, `04_stock_c2_L128`, `13_3p_rebudget_L160` across `--seed {1, 2, 3}`, reporting both per-seed rows and Mean ± Std.

## Temporary Storage & Cleanup

- When `/home/tmp` exists (as on `valis`), `run_script` stores all scratch, build, dataset, and `TMPDIR` files under `/home/tmp/$USER/disk_ann` (overridable via `DISKANN_TMP_ROOT`).
- On startup, it automatically migrates cached `data/`, `compute_groundtruth`, and `exp013/logs/` from `/tmp/$USER/disk_ann` into `/home/tmp/$USER/disk_ann` (dropping incomplete `.part` files) and removes `/tmp/$USER/disk_ann`.

## Running

```bash
./tests/013/run_script
```

Smoke test (10k subset, single-threaded, no git commit):

```bash
./tests/013/run_script --smoke10k --no-commit --threads 1
```
