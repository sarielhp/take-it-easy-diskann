# Experiment 011: Fixed Multi-Pass Microsoft DiskANN (T2I r48, Top-Ramp Sweet Spots, DEEP10M)

This experiment extends [Experiment 010](../010/README.md) with the same fixed multi-pass DiskANN patch (`diskann.patch`) across four regimes (20 runs total, ~3.1 hours on `valis` 16T):

1. **`T2I1M_COS r48_a12`** (6 runs): Tight-degree benchmark (`-R 48 -L 96 --alpha 1.2`):
   - `01_stock_c1_L96` (`--num_passes 1`)
   - `03_stock_c3_L96` (`--num_passes 3`, baseline)
   - `05_3p_ramp_fastL96` (`--pass_schedule 8:16:1.0,24:48:1.1,48:96:1.2`)
   - `06_4p_top_ramp` (`--pass_schedule 12:24:1.0,24:48:1.05,36:72:1.12,48:96:1.2`)
   - `07_5p_top_no_ramp` (`--pass_schedule 8:16:1.0,16:32:1.0,24:48:1.0,36:72:1.0,48:96:1.2`)
   - `08_5p_top_ramp` (`--pass_schedule 8:16:1.0,16:32:1.0,24:48:1.05,36:72:1.12,48:96:1.2`)

2. **`T2I1M_COS r64_a12`** (4 runs): Top-ramp sweet spots (`-R 64 -L 96 --alpha 1.2`):
   - `03_stock_c3_L96` (`--num_passes 3`, baseline)
   - `09_4p_top_ramp_v2` (`--pass_schedule 16:32:1.0,32:64:1.05,48:80:1.12,64:96:1.2`)
   - `10_4p_top_ramp_fast` (`--pass_schedule 8:16:1.0,24:48:1.05,48:72:1.12,64:96:1.2`)
   - `11_5p_top_ramp_fast` (`--pass_schedule 8:16:1.0,16:28:1.0,28:48:1.05,48:72:1.12,64:96:1.2`)

3. **`GIST1M r64_a12`** (4 runs): Top-ramp sweet spots (`-R 64 -L 96 --alpha 1.2`):
   - `03_stock_c3_L96` (`--num_passes 3`, baseline)
   - `09_4p_top_ramp_v2`
   - `10_4p_top_ramp_fast`
   - `11_5p_top_ramp_fast`

4. **`DEEP10M r64_a12`** (6 runs, skipped cleanly if `base.10M.fbin` is absent): 10M scale-up (`-R 64 -L 96 --alpha 1.2`):
   - `01_stock_c1_L96` (`--num_passes 1`)
   - `03_stock_c3_L96` (`--num_passes 3`, baseline)
   - `05_3p_ramp_fastL96` (`--pass_schedule 8:16:1.0,24:48:1.1,64:96:1.2`)
   - `06_4p_top_ramp` (`--pass_schedule 12:24:1.0,32:64:1.05,48:80:1.12,64:96:1.2`)
   - `07_5p_top_no_ramp` (`--pass_schedule 8:16:1.0,16:32:1.0,32:64:1.0,48:80:1.0,64:96:1.2`)
   - `08_5p_top_ramp` (`--pass_schedule 8:16:1.0,16:32:1.0,32:64:1.05,48:80:1.12,64:96:1.2`)

## Running

```bash
./tests/011/run_script
```

Smoke test (10k subset, single-threaded, no git commit):

```bash
./tests/011/run_script --smoke10k --no-commit --threads 1
```
