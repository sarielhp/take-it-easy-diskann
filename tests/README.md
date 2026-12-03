# Remote Experiment Protocol (`tests/NNN/`)

This directory establishes a reproducible, Git-synced workflow for running heavy C++ (`ParlayANN`) benchmarks on a remote multi-core machine (e.g., `valis`) without exposing direct SSH access.

## Directory Layout

Each numbered experiment lives in `tests/NNN/` (`001`, `002`, `003`, ...):

```text
tests/
  README.md
  001/
    README.md          # Experiment goals, configs, and exact run command
    run_script         # Self-contained executable Ruby runner
    parlayann.patch    # Exact ParlayANN diff used by this experiment
    results/           # Generated on the remote machine and committed back
      summary.md
      csv/*.csv
```

## Workflow

1. **Local setup:** Create `tests/NNN/` (`README.md`, `run_script`, `parlayann.patch`), verify `run_script` locally (`ruby -c`, `ruby-audit`, and `--smoke10k --no-commit`), then commit and `sync_all`.
2. **Remote run:** Pull via `sync_all` on the remote host, run `./tests/NNN/run_script` (inside `tmux`). The script builds under `/tmp/$USER/disk_ann/`, runs the benchmark matrix, writes `tests/NNN/results/`, and automatically runs `git add` + `git commit` on `tests/NNN/results/`.
3. **Sync back:** Push/sync via `sync_all` from the remote host and pull locally.
4. **Versioning:** Never overwrite an existing `tests/NNN/` for a new experiment; create `tests/002/`, `tests/003/`, etc., so every historical script and patch remains preserved.
