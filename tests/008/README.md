# Experiment `008`: Matched-Budget 2×2 Factorial (`c3_L96` vs $\alpha$-Ramp vs Progressive `(R, L)`)

Isolates the source of `08_5p_top_ramp_fastL96`'s `+10–11%` `iQPS@99` gain in `tests/007` at matched 3-pass `L = 96` build budget (`20` runs total, ~2.4 hours on `valis` 16T):
1. **Does a 3rd pass at `L = 96` alone (`02_stock_c3_L96`) explain it?**
2. **Does adding $\alpha$-ramping alone (`03_stock_c3_L96_ramp`) explain it?**
3. **Does progressive `(R, L)` alone (`04_5p_top_no_ramp`) or combined (`05_5p_top_ramp`, `06_4p_top_ramp`, `07_3p_top_ramp`) win?**

## Matrix (20 runs total)
- **`SIFT1M r64_a12` (7 runs) & `T2I1M_COS r64_a12` (7 runs):**
  - `01_stock_c2_L96`: `-R 64 -L 96 -alpha 1.2 -num_passes 2`
  - `02_stock_c3_L96`: `-R 64 -L 96 -alpha 1.2 -num_passes 3` (baseline)
  - `03_stock_c3_L96_ramp`: `-R 64 -L 96 -alpha 1.2 -pass_schedule 64:96:1.0,64:96:1.1,64:96:1.2`
  - `04_5p_top_no_ramp`: `-R 64 -L 96 -alpha 1.2 -pass_schedule 8:16:1.0,16:32:1.0,32:64:1.0,48:80:1.0,64:96:1.2`
  - `05_5p_top_ramp`: `-R 64 -L 96 -alpha 1.2 -pass_schedule 8:16:1.0,16:32:1.0,32:64:1.05,48:80:1.12,64:96:1.2`
  - `06_4p_top_ramp`: `-R 64 -L 96 -alpha 1.2 -pass_schedule 12:24:1.0,32:64:1.05,48:80:1.12,64:96:1.2`
  - `07_3p_top_ramp`: `-R 64 -L 96 -alpha 1.2 -pass_schedule 16:32:1.0,48:80:1.1,64:96:1.2`
- **`GIST1M r64_a12` (6 runs):** `01, 02, 03, 04, 05, 07`.

## Usage (on `valis`)
```bash
./tests/008/run_script
```
Options: `--smoke10k`, `--no-commit`, `--threads N`.
