# Experiment `018` — 3-Seed Rust DiskANN3 Validation (`T2I1M_COS` & `GIST1M`)

## Objective
Validate `13_3p_rebudget_L160` against `03_stock_c3_L96` and `04_stock_c2_L128` across `--seed 1, 2, 3` on Microsoft's active Rust **DiskANN3** (`microsoft/DiskANN` `main`, `diskann-inmem`) on `T2I1M_COS` and `GIST1M`, reporting per-seed metrics and Mean ± Std.

## Matrix (`18` runs by default)
- Datasets: `t2i1m_cos`, `gist1m`
- Methods: `03_stock_c3_L96`, `04_stock_c2_L128`, `13_3p_rebudget_L160`
- Seeds: `1, 2, 3` (`--seed`)

## Usage
```bash
# Quick local single-threaded 10K sanity check:
./tests/018/run_script --smoke10k --threads 1 --no-commit

# Full 3-seed validation on valis (16T, ~3h):
./tests/018/run_script

# Subset of seeds/datasets if needed:
./tests/018/run_script --datasets t2i1m_cos --seeds 1,2,3 --no-commit
```
