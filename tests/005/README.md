# Experiment `005`: Progressive Multi-Pass Schedules (`Very Sparse → Sparse → Regular`)

Tests geometric multigrid / progressive-refinement pass schedules via the new `-pass_schedule R1:L1:a1,R2:L2:a2,...` flag in [parlayann.patch](parlayann.patch):
- **Hypothesis:** Replacing the cold empty-graph start of sparse Pass 1 (`R=16, L=32`) with a dirt-cheap navigable skeleton (`R=6..8, L=12..16`, ~2–5% of a full pass) yields a cleaner warm graph for subsequent passes, matching or beating 2-pass and 3-pass stock Vamana while closing the high-D (`GIST1M`) and OOD (`Text2Image-1M`) recall gaps.

## Matrix (48 runs total)
- **`r64_a12`** (`R=64, L=128, α=1.2`) on `SIFT1M` (`11` methods), `T2I1M_COS` (`11` methods), and `GIST1M` (`10` methods: `01..10`):
  - Baselines: `01_stock_c1`, `02_stock_c2`, `03_stock_c3`
  - 2-pass sparse: `04_2p_16_64` (`16:32:1.0,64:128:1.2`), `05_2p_24_64` (`24:48:1.0,64:128:1.2`)
  - 3-pass progressive: `06_3p_8_16_64` (`8:16:1.0,16:32:1.0,64:128:1.2`), `07_3p_8_24_64` (`8:16:1.0,24:48:1.0,64:128:1.2`)
  - 4-pass geometric doubling: `08_4p_8_16_32_64` (`8:16:1.0,16:32:1.0,32:64:1.0,64:128:1.2`)
  - 3-pass progressive + final-pass `PrunerHybrid`: `09_3p_8_24_64_hyb` (`-hybrid_k 16 -hybrid_pass2_only`), `10_3p_8_24_64_hyb_ap` (`+ -hybrid_anchor_prune`)
  - 3-pass progressive + reduced final `L`: `11_3p_8_24_64_fastL` (`8:16:1.0,24:48:1.0,64:96:1.2`, on `SIFT1M` & `T2I1M_COS`)
- **`r48_a12`** (`R=48, L=88, α=1.2`) on `SIFT1M` (`8` methods) and `T2I1M_COS` (`8` methods):
  - `01_stock_c1`, `02_stock_c2`, `03_stock_c3`, `04_2p_16_48` (`16:32:1.0,48:88:1.2`), `06_3p_6_16_48` (`6:12:1.0,16:32:1.0,48:88:1.2`), `08_4p_6_12_24_48` (`6:12:1.0,12:24:1.0,24:48:1.0,48:88:1.2`), `09_3p_6_16_48_hyb` (`-hybrid_k 12 -hybrid_pass2_only`), `10_3p_6_16_48_hyb_ap` (`+ -hybrid_anchor_prune`).

## Usage (on `valis`)
```bash
./tests/005/run_script
```
Options: `--smoke10k`, `--no-commit`, `--threads N`.
