# Experiment `004`: High-D (`GIST1M`) & OOD Cross-Modal (`Text2Image-1M` Cosine)

Tests whether Sparse Pass 1 and `PrunerHybrid` (`-hybrid_anchor_prune` / `c2f`) generalize to:
1. **`GIST1M` (`960D` Euclidean):** `n = 1,000,000`, `d = 960`, `n_q = 1,000` (high-dimensional stress test).
2. **`Text2Image-1M` (`t2i1m_cos`, `200D` OOD cross-modal cosine):** `n = 1,000,000` image embeddings, `d = 200`, `n_q = 10,000` text queries. Both base and query vectors are pre-normalized to unit L2 norm so `ParlayANN`'s AVX2+FMA `Euclidian` kernel evaluates exact cosine distance ($\|p - q\|_2^2 = 2(1 - \cos\theta)$) with full `PrunerHybrid` law-of-cosines support and exact `compute_groundtruth` parity.

## Matrix (18 methods × 2 datasets = 36 runs)
- **`r64_a12`** (`R=64, L=128, α=1.2`): `01_stock_c1`, `02_stock_c2`, `04_sparse_p1_r12_c2`, `05_sparse_p1_r16_c2`, `06_sparse_p1_r16_hyb_p2`, `07_sparse_p1_r16_hyb_ap_p2`, `08_hybrid_c1_k16`, `10_rand_anchors_c1_k16`.
- **`r48_a12`** (`R=48, L=88, α=1.2`, `early_R=16, early_L=32, k=12`): `01_stock_c1`, `02_stock_c2`, `05_sparse_p1_c2`, `06_sparse_p1_hyb_p2`, `07_sparse_p1_hyb_ap_p2`, `12_combo_c1`.
- **`r48_a144`** (`R=48, L=88, α=1.44`, `early_R=16, early_L=32, k=12`): `01_stock_c1`, `02_stock_c2`, `06_sparse_p1_hyb_p2`, `12_combo_c1`.

## Dataset Cache (`/tmp/$USER/disk_ann/data/{gist,t2i}`)
- **`GIST1M`:** Uses `/home/data/nn/gist/` or `data/gist/` if present; otherwise downloads `ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz` and converts `gist_base.fvecs` / `gist_query.fvecs` to `.fbin`.
- **`Text2Image-1M`:** Uses `/home/data/nn/{t2i,text2image}/` or `data/t2i/` if present; otherwise downloads HTTP byte ranges (`0-800000007` of `base.10M.fbin` and `0-8000007` of `query.public.100K.fbin` from `storage.yandexcloud.net/yandex-research/ann-datasets/T2I/`), L2-normalizes to unit norm (`base.1M.norm.fbin`, `query.10K.norm.fbin`), and computes 100-NN `.ibin` groundtruth.

## Usage (on `valis`)
```bash
./tests/004/run_script
```
Options: `--smoke10k`, `--no-commit`, `--threads N`.
