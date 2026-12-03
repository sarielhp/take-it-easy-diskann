# Experiment `016` — Navigability, Monotonicity & Beam-Search Escape in Microsoft DiskANN

## Research Question
Many theoretical analyses of DiskANN/Vamana and proximity-graph ANNS assume the constructed graph is **globally navigable** (MSNET: for every $u \neq v$, there exists $w \in N_{\text{out}}(u)$ with $d(w, v) < d(u, v)$) or satisfies **$\alpha$-shortcut reachability** ($d(w, v) \le d(u, v)/\alpha$), which would allow $L=1$ greedy routing to succeed without backtracking.

This experiment measures on real 1M DiskANN graphs (`SIFT1M`, `T2I1M_COS`, `GIST1M`) across `01_stock_c1_L96`, `03_stock_c3_L96`, and `13_3p_rebudget_L160` (`--seed 1`):
1. **Pairwise local navigability & $\alpha$-shortcut rates** across $100{,}000$ random pairs $(u, v) \in P \times P$.
2. **In-graph target routing** ($10{,}000$ random $v \in P$ from medoid $s$): pure greedy ($L=1$) reachability vs. standard beam ($L \in \{10, 50, 100\}$) vs. strictly-monotone beam (only enqueueing $w$ with $d(w, v) < d(u, v)$).
3. **Real query beam sweeps** ($L \in \{1, 2, 4, 10, 20, 50, 100, 200, 400\}$): Standard vs. Strictly-Monotone Recall@1 and Recall@10, expanded-node local-minimum fraction, expanded-node $\alpha$-shortcut fraction, and winning-path uphill-step fraction.

## Usage
```bash
# Quick local single-threaded 10K sanity check (does not commit):
./tests/016/run_script --smoke10k --threads 1 --no-commit

# Full 1M suite on valis (16T):
./tests/016/run_script

# Subset of datasets:
./tests/016/run_script --datasets sift1m,t2i1m_cos --no-commit
```
