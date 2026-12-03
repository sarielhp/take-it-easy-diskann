# Experiment `007`: Matched-`L` Stock Controls & `k = 2, 3, 4, 5`-Pass Progressive Sweep

Answers two key follow-up questions from `tests/006`:
1. **Matched-`L` controls (`02_stock_c2_L96`, `03_stock_c2_L80`, `02_stock_c2_L64`):** Does stock 2-pass Vamana at `L = 96` (`L = 80`, `L = 64`) already match `12_4p_alpha_ramp_fastL96`, or is the progressive multi-pass + $\alpha$-ramp schedule genuinely superior?
2. **Optimal number of rounds (`k ∈ {2, 3, 4, 5}`):** Compares 2-pass, 3-pass, 4-pass, and two 5-pass schedules (bottom-extended `4:8` vs top-extended `48:80`) at matched final `(R, L)`, and runs `06_4p_ramp_fastL96` on **`DEEP10M`**.

Summary tables in `tests/007/results/summary.md` report **linearly interpolated** `iQPS` / `iCmp` and compare against the matched-`L` stock baseline (`02_stock_c2_L96` or `02_stock_c2_L64`).

## Matrix (35 runs total)
- **`SIFT1M` & `T2I1M_COS` (`r64_a12`, 9 methods each):**
  - `01_stock_c2_L128`, `02_stock_c2_L96`, `03_stock_c2_L80`
  - `04_2p_ramp_fastL96` (`24:48:1.1,64:96:1.2`)
  - `05_3p_ramp_fastL96` (`8:16:1.0,24:48:1.1,64:96:1.2`)
  - `06_4p_ramp_fastL96` (`8:16:1.0,16:32:1.0,32:64:1.1,64:96:1.2`)
  - `07_5p_bot_ramp_fastL96` (`4:8:1.0,8:16:1.0,16:32:1.0,32:64:1.1,64:96:1.2`)
  - `08_5p_top_ramp_fastL96` (`8:16:1.0,16:32:1.0,32:64:1.05,48:80:1.12,64:96:1.2`)
  - `09_3p_ramp_fastL80` (`8:16:1.0,24:48:1.1,64:80:1.2`)
- **`T2I1M_COS` (`r48_a12`, 5 methods):**
  - `01_stock_c2_L88`, `02_stock_c2_L64`, `05_3p_ramp_fastL64`, `06_4p_ramp_fastL64`, `07_5p_bot_ramp_fastL64`
- **`GIST1M` (`r64_a12`, 7 methods):**
  - `01_stock_c2_L128`, `02_stock_c2_L96`, `04_2p_ramp_fastL96`, `05_3p_ramp_fastL96`, `06_4p_ramp_fastL96`, `07_5p_bot_ramp_fastL96`, `08_5p_top_ramp_fastL96`
- **`DEEP10M` (`r64_a12`, 5 methods, skipped if `base.10M.fbin` is absent):**
  - `02_stock_c2_L96`, `04_2p_ramp_fastL96`, `05_3p_ramp_fastL96`, `06_4p_ramp_fastL96`, `07_5p_bot_ramp_fastL96`

## Usage (on `valis`)
```bash
./tests/007/run_script
```
Options: `--smoke10k`, `--no-commit`, `--threads N`.
