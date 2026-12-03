# Experiment `010`: Fixed Multi-Pass Microsoft `DiskANN`

Re-runs the `tests/009` `microsoft/DiskANN` (`cpp_main`) matrix with the two multi-pass bugs fixed in [diskann.patch](diskann.patch):
1. **Union existing neighbors on Pass 2+ (`_merge_existing_neighbors`):** `search_for_point_and_prune` now merges `_graph_store->get_neighbours(location)` into `pool` before `prune_neighbors`, matching Algorithm 1 of the DiskANN paper and `ParlayANN` instead of discarding Pass-1 reverse edges.
2. **Exact intermediate $\alpha$ stepping in `occlude_list`:** Clamps `next_alpha = cur_alpha * 1.2f` to `alpha` when `cur_alpha < alpha < next_alpha`, so intermediate $\alpha \in (1.0, 1.2)$ (`1.05`, `1.1`, `1.12`) actually take effect.

## Matrix (23 runs total)
Identical to `tests/009`: `SIFT1M` (`8` runs), `T2I1M_COS` (`8` runs), and `GIST1M` (`7` runs) at `r64_a12`.

## Usage (on `valis`)
```bash
./tests/010/run_script
```
Options: `--smoke10k`, `--no-commit`, `--threads N`.
