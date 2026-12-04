# Experiment `020` — Main-Schedule Ablation & Navigability Audit v2

## Objective

Addresses the two remaining empirical gaps noted in `reviews/001.md`:

1. **Part A — Ablating `13_3p_rebudget_L160` itself** (`T2I1M_COS` and `GIST1M`, plus `03`/`13` baselines on `SIFT1M`; `--seed 1`, `R=64`, `alpha=1.2`):
   - `03_stock_c3_L96`: uniform 3-pass baseline (`64:96:1.0, 64:96:1.0, 64:96:1.2`).
   - `13_3p_rebudget_L160`: main 3-pass reallocated schedule (`12:24:1.0, 32:64:1.1, 64:160:1.2`).
   - `20_stock_c1_L224`: build-time-matched 1-pass baseline (`-R 64 -L 224 --alpha 1.2 --num_passes 1`).
   - `21_2p_rebudget_L160`: 2-pass progressive (`32:64:1.0, 64:160:1.2`), testing whether Pass 1 (`12:24:1.0`) is needed.
   - `22_3p_rebudget_noramp_L160`: 3-pass progressive without intermediate $\alpha$-ramping (`12:24:1.0, 32:64:1.0, 64:160:1.2`), testing whether $\alpha_2=1.1$ helps at $L_3=160$.

2. **Part B — Navigability Audit v2** (`analyze_navigability_v2.cpp` on `03_stock_c3_L96` and `13_3p_rebudget_L160` across `T2I1M_COS`, `GIST1M`, and `SIFT1M`):
   - Computes $\alpha$-shortcut satisfaction along search trajectories toward the **true 1-NN $p^* \in P$** (`exp_pstar_alpha_sq_pct` and `exp_pstar_alpha_l2_pct`) in addition to query-relative $q \notin P$ checks.
   - Runs a capped (`max_exp = 2000`) best-first strictly-monotone search from the medoid to separate queries with a certified monotone path (`mono_bf_r1_pct`), queries with a certified empty monotone subgraph (`mono_bf_exhausted_pct`), and capped queries (`mono_bf_capped_pct`).

## Usage

```bash
# 1. Recommended full run on 16-thread valis (~1.7–1.9 hours; mostly GIST1M builds):
./paper/exp020/run_script --no-commit

# 2. Fast OOD-only run (~15–18 minutes on 16-thread valis; T2I1M_COS + SIFT1M):
./paper/exp020/run_script --datasets t2i1m_cos,sift1m --no-commit

# 3. Navigability v2 audit only (~45–50 minutes on 16-thread valis with GIST1M; ~5–6 minutes with t2i1m_cos,sift1m):
./paper/exp020/run_script --only-nav --no-commit

# 4. Quick local 10K sanity check (requires sanity10k data under TMP_ROOT):
./paper/exp020/run_script --smoke10k --threads 1 --no-commit
```

## Outputs
- `results/csv/<dataset>_r64_a12_<method>.csv` — Standard Recall@10 vs. QPS / Cmp sweeps (`L in [10, 800]`).
- `results/nav/<dataset>_<method>.{json,csv}` — Navigability v2 metrics (`p*` shortcuts, monotone reachability, standard vs. monotone sweeps).
- `results/summary.md` — Consolidated Part A and Part B summary tables.
