#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF
from sklearn.preprocessing import normalize

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import read_marker, score_predictions, timed_rows, write_marker  # noqa: E402


def weighted_prediction(sims: np.ndarray, ratings: np.ndarray, k: int, default: float) -> float:
    if sims.size == 0:
        return default
    top = np.argsort(-sims)[:k]
    w = sims[top]
    if np.allclose(w.sum(), 0.0):
        return float(ratings[top].mean())
    return float(np.dot(w, ratings[top]) / np.abs(w).sum())


def main() -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Embedding kNN (NMF on playlist-item matrix) with exact + HNSW.")
    parser.add_argument("--prepared-dir", type=Path, default=root.parent / "prepare_data" / "checkpoints")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs")
    parser.add_argument("--checkpoint-dir", type=Path, default=root / "checkpoints")
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hnsw-candidates", type=int, default=200)
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-ef-construction", type=int, default=200)
    parser.add_argument("--hnsw-ef-search", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="", help="Optional run folder name.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    prep = args.prepared_dir.resolve()
    run_name = args.run_name.strip() or f"nmf_d{args.embedding_dim}_k{args.k}"
    out_dir = args.output_dir.resolve() / run_name
    cp_dir = args.checkpoint_dir.resolve() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cp_dir.mkdir(parents=True, exist_ok=True)
    final_csv = out_dir / "embed_cooc_knn_metrics.csv"
    if args.resume and read_marker(cp_dir, "train_eval") and final_csv.is_file():
        print("[embed_cooc_knn] resume: nothing to do")
        return 0

    train = pd.read_parquet(prep / "train_ratings.parquet")
    test_seen = pd.read_parquet(prep / "test_seen_ratings.parquet")
    test_unseen = pd.read_parquet(prep / "test_unseen_ratings.parquet")
    n_users_train = int(train["user_idx"].max()) + 1
    n_items = int(max(train["item_idx"].max(), test_seen["item_idx"].max(), test_unseen["item_idx"].max())) + 1
    global_mean = float(train["rating"].mean())

    train_mat = csr_matrix(
        (train["rating"].to_numpy(dtype=np.float64), (train["user_idx"].to_numpy(dtype=np.int32), train["item_idx"].to_numpy(dtype=np.int32))),
        shape=(n_users_train, n_items),
    )
    nmf = NMF(
        n_components=args.embedding_dim,
        init="nndsvda",
        random_state=args.random_state,
        max_iter=200,
    )
    item_emb = nmf.fit_transform(train_mat.T)
    item_emb = normalize(item_emb, norm="l2", axis=1)

    seen_by_user: dict[int, list[tuple[int, float]]] = {}
    for row in test_seen[["user_idx", "item_idx", "rating"]].itertuples(index=False):
        seen_by_user.setdefault(int(row.user_idx), []).append((int(row.item_idx), float(row.rating)))

    def predict_exact(r: tuple) -> float:
        user_idx, target_item = int(r[0]), int(r[1])
        seen = seen_by_user.get(user_idx)
        if not seen:
            return global_mean
        cand_items = np.array([x[0] for x in seen], dtype=np.int32)
        cand_ratings = np.array([x[1] for x in seen], dtype=np.float64)
        sims = item_emb[cand_items] @ item_emb[target_item]
        return weighted_prediction(sims, cand_ratings, args.k, global_mean)

    rows = list(test_unseen[["user_idx", "item_idx"]].itertuples(index=False, name=None))
    exact_preds, exact_elapsed = timed_rows(predict_exact, rows, warmup=20)
    exact_eval = test_unseen.copy()
    exact_eval["pred_rating"] = exact_preds
    exact_metrics = score_predictions(exact_eval)
    exact_metrics.update(
        {
            "model": "embed_nmf_knn_exact",
            "k": args.k,
            "run_name": run_name,
            "embedding_dim": args.embedding_dim,
            "prediction_seconds": exact_elapsed,
            "rows_per_second": float(len(rows) / exact_elapsed) if exact_elapsed > 0 else 0.0,
        }
    )

    try:
        import hnswlib  # type: ignore
    except ImportError as exc:
        raise RuntimeError("hnswlib is required for HNSW run. Install it in your environment.") from exc

    index = hnswlib.Index(space="cosine", dim=item_emb.shape[1])
    index.init_index(max_elements=n_items, ef_construction=args.hnsw_ef_construction, M=args.hnsw_m)
    index.add_items(item_emb.astype(np.float32), np.arange(n_items, dtype=np.int32))
    index.set_ef(args.hnsw_ef_search)

    def predict_hnsw(r: tuple) -> float:
        user_idx, target_item = int(r[0]), int(r[1])
        seen = seen_by_user.get(user_idx)
        if not seen:
            return global_mean
        seen_items = {x[0]: x[1] for x in seen}
        labels, distances = index.knn_query(item_emb[target_item].astype(np.float32), k=args.hnsw_candidates)
        labels = labels[0]
        sims = 1.0 - distances[0]
        kept_sims, kept_ratings = [], []
        for item_id, sim in zip(labels, sims):
            if item_id == target_item or item_id not in seen_items:
                continue
            kept_sims.append(float(sim))
            kept_ratings.append(float(seen_items[item_id]))
            if len(kept_sims) >= args.k:
                break
        if not kept_sims:
            return predict_exact(r)
        return weighted_prediction(np.array(kept_sims), np.array(kept_ratings), args.k, global_mean)

    hnsw_preds, hnsw_elapsed = timed_rows(predict_hnsw, rows, warmup=20)
    hnsw_eval = test_unseen.copy()
    hnsw_eval["pred_rating"] = hnsw_preds
    hnsw_metrics = score_predictions(hnsw_eval)
    hnsw_metrics.update(
        {
            "model": "embed_nmf_knn_hnsw",
            "k": args.k,
            "run_name": run_name,
            "embedding_dim": args.embedding_dim,
            "prediction_seconds": hnsw_elapsed,
            "rows_per_second": float(len(rows) / hnsw_elapsed) if hnsw_elapsed > 0 else 0.0,
            "hnsw_m": args.hnsw_m,
            "hnsw_ef_construction": args.hnsw_ef_construction,
            "hnsw_ef_search": args.hnsw_ef_search,
            "hnsw_candidates": args.hnsw_candidates,
        }
    )

    pd.DataFrame([exact_metrics, hnsw_metrics]).to_csv(final_csv, index=False)
    write_marker(cp_dir, "train_eval", {"rows": len(rows), "embedding_dim": args.embedding_dim})
    print("[embed_cooc_knn] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
