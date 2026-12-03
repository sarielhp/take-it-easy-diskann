# Experiment `019` — Post-Bitset-Fix 1-Pass `DiskANN` Baseline (`01_stock_c1_L96`)

## Objective
Run the post-bitset-fix C++ `DiskANN` 1-pass baseline (`01_stock_c1_L96`, `-R 64 -L 96 --alpha 1.2 --num_passes 1 --seed 1`) on `T2I1M_COS`, `GIST1M`, and `SIFT1M` using the exact same patched binary as `tests/013`–`015`, so Figure 2 (`fig2_recall_qps.pdf`) plots a consistent post-bitset `1-pass c1 (L=96)` curve across all 1M and 10M panels.

## Usage
```bash
# Quick local single-threaded 10K sanity check:
./tests/019/run_script --smoke10k --threads 1 --no-commit

# Full 1M baseline run on valis (16T, ~10 min):
./tests/019/run_script
```
