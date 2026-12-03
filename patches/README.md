# Standalone Upstream Patches

These patches extract the pure algorithmic and bug-fix changes from our benchmark suites (without CMake/OpenBLAS/benchmark harness scaffolding) so they apply cleanly to upstream repositories:

1. [`diskann_cpp_multipass_and_fixes.patch`](diskann_cpp_multipass_and_fixes.patch) — targets `microsoft/DiskANN` (`cpp_main` branch):
   - **Pass-2+ neighbor union** in `Index::search_for_point_and_prune` (`_merge_existing_neighbors`) so multi-pass `link()` preserves reverse edges from earlier passes.
   - **Exact intermediate $\alpha$-stepping** in `Index::occlude_list` (`min(cur_alpha * 1.2f, alpha)` clamping).
   - **$O(|\text{visited}|)$ `InMemQueryScratch::clear()`** via `_inserted_into_pool_bs_touched`, eliminating the $O(N)$ `bitset::reset()` `memset` cliff at $N \le 10^7$.
   - **Multi-pass schedule & deterministic seed CLI flags** (`--num_passes`, `--pass_schedule R1:L1:a1,...`, `--seed`) in `build_memory_index` and `IndexWriteParameters`.

   Apply to a clean `cpp_main` checkout:
   ```bash
   git apply patches/diskann_cpp_multipass_and_fixes.patch
   ```

2. [`diskann_rust_relink.patch`](diskann_rust_relink.patch) — targets `microsoft/DiskANN` (`main` branch, Rust `diskann` crate):
   - Adds `DiskANNIndex::into_provider` and `DiskANNIndex::relink` to `diskann/src/graph/index.rs` for Pass-2+ graph refinement with existing out-neighbor merging and bounded back-edge insertion.

   Apply to a clean `main` checkout:
   ```bash
   git apply patches/diskann_rust_relink.patch
   ```

The full benchmark-ready patches (including `MEMORY_ONLY` / CBLAS fallbacks and `prog_bench.rs` / `neighborsTime.C` drivers) remain preserved under [`tests/008/parlayann.patch`](../tests/008/parlayann.patch), [`tests/013/diskann.patch`](../tests/013/diskann.patch), and [`tests/018/diskann_rust.patch`](../tests/018/diskann_rust.patch).
