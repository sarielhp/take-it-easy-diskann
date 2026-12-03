# Experiment 015: Clean 3-Seed `SIFT1M` (`L_search <= 800`)

This standalone run (`9` runs, ~18 minutes on `valis` `16T`) evaluates `SIFT1M r64_a12` across 3 seeds (`--seed 1, 2, 3`) for `{03_stock_c3_L96, 04_stock_c2_L128, 13_3p_rebudget_L160}` using the standard `SEARCH_LS` (`10..800`) matching `tests/012` and `tests/013` for Hero Table 3, reusing cached datasets and binaries under `/home/tmp/$USER/disk_ann`.

## Running

```bash
./tests/015/run_script
```

Smoke test (10k subset, single-threaded, no git commit):

```bash
./tests/015/run_script --smoke10k --no-commit --threads 1
```
