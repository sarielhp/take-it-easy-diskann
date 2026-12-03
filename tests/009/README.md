# Experiment `009`: Microsoft `DiskANN` Validation of Progressive Multi-Pass Vamana

Cross-implementation validation on **`microsoft/DiskANN`** (`cpp_main`, in-memory Vamana via `build_memory_index` + `search_memory_index`) to verify that our progressive `(R, L)` + $\alpha$-ramp findings generalize beyond `ParlayANN` to DiskANN's asynchronous lock-based `link()` implementation.

[diskann.patch](diskann.patch) adds:
- `-DMEMORY_ONLY=ON` + automatic OpenBLAS / optional-`tcmalloc` fallback in CMake (so `build_memory_index` and `search_memory_index` compile cleanly without Intel MKL or `libaio`).
- `--num_passes` and `--pass_schedule R1:L1:a1,R2:L2:a2,...` to `build_memory_index` / `Index::build_with_data_populated()`.

## Matrix (23 runs total)
- **`SIFT1M` (`128D` L2, 8 runs) & `T2I1M_COS` (`200D` L2-normalized cosine, 8 runs):**
  - `01_stock_c1_L100`: `-R 64 -L 100 --alpha 1.2 --num_passes 1` (DiskANN default)
  - `02_stock_c2_L96`: `-R 64 -L 96 --alpha 1.2 --num_passes 2`
  - `03_stock_c3_L96`: `-R 64 -L 96 --alpha 1.2 --num_passes 3` (matched-budget baseline)
  - `04_stock_c3_L96_ramp`: `--pass_schedule 64:96:1.0,64:96:1.1,64:96:1.2`
  - `05_3p_ramp_fastL96`: `--pass_schedule 8:16:1.0,24:48:1.1,64:96:1.2`
  - `06_4p_top_ramp`: `--pass_schedule 12:24:1.0,32:64:1.05,48:80:1.12,64:96:1.2`
  - `07_5p_top_no_ramp`: `--pass_schedule 8:16:1.0,16:32:1.0,32:64:1.0,48:80:1.0,64:96:1.2`
  - `08_5p_top_ramp`: `--pass_schedule 8:16:1.0,16:32:1.0,32:64:1.05,48:80:1.12,64:96:1.2`
- **`GIST1M` (`960D` L2, 7 runs):** Same set omitting `06_4p_top_ramp`.

## Usage (on `valis`)
```bash
./tests/009/run_script
```
Options: `--smoke10k`, `--no-commit`, `--threads N`.
