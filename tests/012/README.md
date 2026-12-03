# Experiment 012: Budget-Reallocated Progressive Multi-Pass Microsoft DiskANN + O(visited) Bitset Clear

This experiment tests the **budget reallocation** hypothesis on `SIFT1M`, `T2I1M_COS`, and `GIST1M` (`r64_a12`, 15 runs total, ~1.7 hours on `valis` 16T) using Microsoft DiskANN (`diskann.patch`):

- **Core hypothesis:** Uniform multi-pass Vamana (`03_stock_c3_L96`) spends equal `L=96` effort on early passes whose edges are later pruned/replaced. Shifting early-pass savings into a wider final pass (`L=128`, `144`, `160`) at matched total build time should improve final graph quality across both hard (`T2I1M_COS`, `GIST1M`) and easy (`SIFT1M`) datasets.
- **Methods (`r64_a12`):**
  1. `03_stock_c3_L96` (`-R 64 -L 96 --alpha 1.2 --num_passes 3`, baseline)
  2. `04_stock_c2_L128` (`-R 64 -L 128 --alpha 1.2 --num_passes 2`, matched-`L` 2-pass control)
  3. `12_3p_rebudget_L144` (`--pass_schedule 12:24:1.0,32:64:1.1,64:144:1.2`)
  4. `13_3p_rebudget_L160` (`--pass_schedule 12:24:1.0,32:64:1.1,64:160:1.2`)
  5. `14_4p_rebudget_L128` (`--pass_schedule 12:24:1.0,28:56:1.05,48:80:1.12,64:128:1.2`)
- **Patch addition (`diskann.patch`):** Replaces `InMemQueryScratch::clear()`'s full `_inserted_into_pool_bs->reset()` (`memset`) with $O(\text{visited})$ clearing via `_inserted_into_pool_bs_touched`, eliminating the ~430s/pass `memset` overhead at `N = 10M` (`MAX_POINTS_FOR_USING_BITSET = 10000000`).

## Running

```bash
./tests/012/run_script
```

Smoke test (10k subset, single-threaded, no git commit):

```bash
./tests/012/run_script --smoke10k --no-commit --threads 1
```
