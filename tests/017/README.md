# Experiment `017` — Cross-Engine Replication on Rust DiskANN3 (`microsoft/DiskANN` `main`)

## Objective
Replicate our budget-reallocated progressive multi-pass Vamana schedule (`13_3p_rebudget_L160`) on Microsoft's active Rust **DiskANN3** (`microsoft/DiskANN` `main` branch, `diskann-inmem`), alongside `01_stock_c1_L96`, `03_stock_c3_L96`, and `04_stock_c2_L128` (`--seed 1`), across `SIFT1M`, `T2I1M_COS`, and `GIST1M`.

## Patch (`diskann_rust.patch`)
1. `diskann/src/graph/index.rs`: adds `DiskANNIndex::into_provider` and `DiskANNIndex::relink` (Pass 2+ search + existing out-neighbor merge via `robust_prune_with` + back-edge insertion).
2. `diskann-inmem/examples/prog_bench.rs`: standalone benchmark driver supporting `--pass_schedule R1:L1:a1,...`, deterministic `--seed` Fisher-Yates visit order, final degree-cap `prune_range`, and multi-threaded `Knn` search sweeps outputting standard CSVs.

## Usage
```bash
# Quick local single-threaded 10K sanity check:
./tests/017/run_script --smoke10k --threads 1 --no-commit

# Full 1M suite on valis (16T):
./tests/017/run_script
```
