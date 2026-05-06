# Final Project — Spotify Playlist kNN vs Embeddings (CSC 6711)

This repository contains the **course final project** for *Recommendation Systems*: an empirical comparison of **item–item kNN** on raw playlist–track interactions versus **kNN in learned item-embedding space**, including **exact** nearest-neighbor search and **HNSW** approximate search. Experiments use the **Spotify Million Playlist Dataset (MPD)**.

The executable pipeline, Slurm wrappers, and the **primary narrative artefact** (results notebook) live in **`spotify_parallel_knn/`**. This README orients the repository for reviewers and future readers.

---

## Research questions

1. **Accuracy:** Do dense **item embeddings** (low-rank factorizations of the interaction matrix) improve **RMSE** and **MAE** versus **raw** interaction kNN on held-out playlist–track pairs?
2. **Efficiency:** Does **HNSW** reduce **batch prediction time** on the same evaluation set compared to **exact** embedding kNN, and what is the tradeoff in error?

These align with the approved team proposal in **`Final Project Proposal.docx`** (and the Canvas assignment PDF **`Canvas_Course_Project_Proposal.pdf`**, if present).

---

## What is in this folder

| Path | Purpose |
|------|---------|
| **`Final Project Proposal.docx`** | Approved proposal (research questions, design, dataset, hypotheses). |
| **`Canvas_Course_Project_Proposal.pdf`** | Canvas export of assignment/proposal context (optional reference). |
| **`spotify_million_playlist_dataset/`** | MPD JSON slices and upstream README; data files are large and not always committed—obtain per course instructions. |
| **`spotify_parallel_knn/`** | Full implementation: data preparation, three model jobs, result aggregation, and **`project_final_results.ipynb`**. |

---

## Methodology (high level)

- **Users:** each MPD **playlist** is treated as one user.
- **Items:** **tracks** (`track_uri`).
- **Target:** a **pseudo-rating** derived from **track position** in the playlist (earlier tracks score higher), so evaluation uses standard **RMSE** and **MAE** on held-out pairs.
- **Split:** **group holdout by playlist** (no playlist in both train and test), then **seen vs unseen** rows within test playlists (same design philosophy as earlier course projects). Details are documented in **`spotify_parallel_knn/README.md`** and in **`spotify_parallel_knn/project_final_results.ipynb`**.
- **Models:**
  - **Raw kNN:** cosine item–item kNN on the sparse training matrix.
  - **Embedding kNN (SVD):** `TruncatedSVD` item factors; kNN in embedding space; **exact** vs **HNSW**.
  - **Embedding kNN (NMF):** non-negative factorization item vectors; same **exact** vs **HNSW** protocol (second embedding family, runnable in parallel).

---

## Dependencies

- **Python 3** with: `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyarrow`, `matplotlib`, `seaborn`, **`hnswlib`** (for approximate neighbors).
- **Conda** environment name defaults to `csc_6711` in the Slurm scripts (override with `CONDA_ENV_NAME`).

---

## How to run (summary)

Full command-line options, Slurm examples, and sweep semantics are in **`spotify_parallel_knn/README.md`**. Typical order:

1. **Prepare** interactions and splits (must finish before model jobs):

   ```bash
   cd spotify_parallel_knn/prepare_data   # from repository root
   sbatch run.sh -- --max-slices 30
   ```

2. **Model jobs** (can run in parallel after step 1):

   ```bash
   cd spotify_parallel_knn/raw_knn && sbatch run.sh -- --k 40
   cd spotify_parallel_knn/embed_mf_knn && sbatch run.sh -- --embedding-dim 64 --k 40
   cd spotify_parallel_knn/embed_cooc_knn && sbatch run.sh -- --embedding-dim 64 --k 40
   ```

3. **Merge metrics** and **report**:

   ```bash
   cd spotify_parallel_knn
   python collect_results.py
   ```

   Open and run **`project_final_results.ipynb`** top-to-bottom for tables, RMSE/MAE/time plots, and exact-vs-HNSW paired comparisons.

`--max-slices` may range from **1** to **1000** (one slice file per thousand playlists in the full MPD).

---

## Outputs

- Per-job metrics under `spotify_parallel_knn/*/outputs/<run_name>/` (no overwrites when sweeping `k` or embedding dimension; see `spotify_parallel_knn/README.md`).
- Combined table: **`spotify_parallel_knn/outputs/model_comparison.csv`**.
- **Main readable deliverable:** **`spotify_parallel_knn/project_final_results.ipynb`**.

---

## Citing the dataset

If you publish or submit write-ups, cite the MPD as required by the dataset maintainers. The official citation appears in **`spotify_million_playlist_dataset/README.md`** (RecSys Challenge 2018 paper).

---

## License and use

Usage of the Million Playlist Dataset is subject to the **license terms** linked from the dataset documentation. Do not redistribute raw MPD files contrary to those terms.
