# Experiment `006`: `DEEP10M` Scaling + `4p`/`fastL` Sweep + Progressive $\alpha$ Ramp

Scales the `tests/005` progressive multi-pass + `fastL` winners to **`DEEP10M` (`10M × 96D`)**, sweeps aggressive `fastL` (`L_final ∈ {80, 96}` on `r64_a12`, `L_final = 64` on `r48_a12`) after 3-pass and 4-pass geometric warm-ups, and tests a **progressive $\alpha$ ramp** (`1.0 → 1.0 → 1.1 → 1.2`) to test if it closes the remaining `GIST1M` 99%-recall gap.

Summary tables in `tests/006/results/summary.md` report **linearly interpolated** `iQPS` / `iCmp` from the Recall–QPS curves to eliminate discrete-`Q` staircase jitter.

## Matrix (35 runs total)
- **`SIFT1M` & `T2I1M_COS` (`r64_a12`, 8 methods each):**
  - `01_stock_c1`, `02_stock_c2`
  - `07_3p_8_24_64_fastL96` (`8:16:1.0,24:48:1.0,64:96:1.2`), `08_3p_8_24_64_fastL80` (`...64:80:1.2`)
  - `09_4p_8_16_32_64_fastL96` (`8:16:1.0,16:32:1.0,32:64:1.0,64:96:1.2`), `10_4p_8_16_32_64_fastL80` (`...64:80:1.2`)
  - `11_4p_alpha_ramp` (`8:16:1.0,16:32:1.0,32:64:1.1,64:128:1.2`), `12_4p_alpha_ramp_fastL96` (`...64:96:1.2`)
- **`T2I1M_COS` (`r48_a12`, 5 methods):**
  - `02_stock_c2`, `08_4p_6_12_24_48`, `09_4p_6_12_24_48_fastL64`, `10_4p_6_12_24_48_alpha_ramp`, `11_4p_6_12_24_48_ramp_fastL64`
- **`GIST1M` (`r64_a12`, 6 methods):**
  - `02_stock_c2`, `07_3p_8_24_64_fastL96`, `09_4p_8_16_32_64_fastL96`, `11_4p_alpha_ramp`, `12_4p_alpha_ramp_fastL96`, `13_3p_12_32_64_ramp` (`12:24:1.0,32:64:1.1,64:128:1.2`)
- **`DEEP10M` (`r64_a12`, 8 methods, skipped if `base.10M.fbin` is absent):**
  - `01_stock_c1`, `02_stock_c2`, `04_2p_16_64`, `06_3p_8_24_64`, `07_3p_8_24_64_fastL96`, `08_4p_8_16_32_64`, `09_4p_8_16_32_64_fastL96`, `11_4p_alpha_ramp`

## Usage (on `valis`)
```bash
./tests/006/run_script
```
Options: `--smoke10k`, `--no-commit`, `--threads N`.
