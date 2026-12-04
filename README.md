# Take It Easy: Improving DiskANN via Lighter Early Passes

Codebase, upstream patches, reproducible benchmark scripts/CSVs, and paper PDF investigating **budget-reallocated progressive multi-pass Vamana** (`12:24:1.0 -> 32:64:1.1 -> 64:160:1.2`), upstream `microsoft/DiskANN` systems bottlenecks, and non-monotonic beam escape.

## Repository Layout

- [`paper/main.pdf`](paper/main.pdf) — Paper PDF.
- [`paper/exp020/`](paper/exp020/) — Follow-up schedule isolation and navigability v2 suite (`analyze_navigability_v2.cpp`, runner, and results).
- [`tests/`](tests/) — Versioned C++ (`ParlayANN`, `microsoft/DiskANN`) and Rust (`DiskANN3`) experiment suites ([`001`](tests/001)–[`019`](tests/019)), each containing its exact patch, self-contained Ruby runner, and committed CSVs/summaries.
- [`patches/`](patches/) — Standalone upstream patches for `microsoft/DiskANN` (`cpp_main` and Rust `main`); see [`patches/README.md`](patches/README.md).
- [`src/`](src/), [`main/`](main/), [`test/`](test/) — Julia `DiskANN` prototype, screening scripts ([`scripts/`](scripts/)), and unit/smoke test suite ([`test/runtests.jl`](test/runtests.jl)).
- [`summary.md`](summary.md) — Consolidated experimental findings.

## Reproducing Key Workflows

### 1. Run the Julia Prototype Test Suite
```bash
julia --project=. -t 1 -e 'ENV["JULIA_NUM_THREADS"]="1"; ENV["OPENBLAS_NUM_THREADS"]="1"; include("test/runtests.jl")'
```

### 2. Run C++/Rust Benchmark Experiments
See [`tests/README.md`](tests/README.md) for the multi-core runner workflow. Each `tests/NNN/run_script` supports local single-threaded sanity checks via `--smoke10k --threads 1 --no-commit`.

## License

This repository is licensed under the GNU General Public License v3.0 ([`LICENSE`](LICENSE)). Standalone patches under [`patches/`](patches/) targeting `microsoft/DiskANN` are also provided for upstream compatibility under MIT terms.
