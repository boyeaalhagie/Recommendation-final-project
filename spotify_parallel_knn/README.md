# Spotify Final Project (Parallel kNN Jobs)

Project-style implementation aligned with `project_6`:
- staged pipeline with checkpoint markers
- deterministic split protocol
- resumable jobs with simple folder-level outputs
- separate embedding jobs that can run in parallel

## Structure

- `prepare_data/` - parses MPD JSON, creates interaction ratings, and produces split checkpoints.
- `raw_knn/` - baseline item-item kNN on raw interactions (exact search).
- `embed_mf_knn/` - embedding kNN with matrix-factorization-style SVD embeddings (exact + HNSW).
- `embed_cooc_knn/` - second embedding job using NMF embeddings (exact + HNSW).
- `collect_results.py` - merges all metrics into one comparison CSV.

## Dependencies

- Python packages: `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyarrow`
- For HNSW runs: `hnswlib`

## 1) Prepare shared data and split

```bash
cd spotify_parallel_knn/prepare_data   # from repository root
./run.sh --max-slices 30
```

Useful flags:
- `--max-slices N`: number of MPD slice files to load (default 30, max 1000).
- `--resume`: skip if checkpoints already exist.
- `--random-state N`: split seed (default 42).

`--max-slices` range:
- Minimum practical value: `1`
- Maximum possible value: `1000` (the MPD contains 1000 slice files total)

Split strategy (same philosophy as `project_6`):
- group split by user (`playlist_id`) so train/test users are disjoint
- test users then split into `seen` and `unseen` rows with user-level stratification
- users with too few rows are removed from test split for valid seen/unseen construction

## 2) Run model jobs (parallel-ready)

Each job reads from `prepare_data/checkpoints`.

Raw baseline:
```bash
cd spotify_parallel_knn/raw_knn
./run.sh --k 40
```

Embedding job 1 (SVD):
```bash
cd spotify_parallel_knn/embed_mf_knn
./run.sh --embedding-dim 64 --k 40
```

Embedding job 2 (NMF):
```bash
cd spotify_parallel_knn/embed_cooc_knn
./run.sh --embedding-dim 64 --k 40
```

All jobs support `--resume`.

### Avoid overwrite when sweeping `k`

Each model job now writes to a run subfolder under `outputs/` and `checkpoints/`.
If you do not pass `--run-name`, a parameter-based name is used automatically:

- raw: `raw_k<k>`
- SVD embedding: `mf_d<embedding_dim>_k<k>`
- NMF embedding: `nmf_d<embedding_dim>_k<k>`

Examples:
```bash
cd spotify_parallel_knn/raw_knn
./run.sh --k 20
./run.sh --k 40
./run.sh --k 60
```

Custom name (useful for repeated reruns):
```bash
./run.sh --k 40 --run-name raw_k40_trial2
```

## 3) Collect comparison table

```bash
cd spotify_parallel_knn
python collect_results.py
```

Writes:
- `outputs/model_comparison.csv`

## Output files

- `prepare_data/outputs/split_summary.csv`
- `raw_knn/outputs/<run_name>/raw_knn_metrics.csv`
- `embed_mf_knn/outputs/<run_name>/embed_mf_knn_metrics.csv`
- `embed_cooc_knn/outputs/<run_name>/embed_cooc_knn_metrics.csv`
- `outputs/model_comparison.csv`

Each metrics CSV includes:
- `rmse`, `mae`
- prediction runtime and throughput
- model settings (`k`, embedding dimension, HNSW params where applicable)

