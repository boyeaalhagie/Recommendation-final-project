#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import read_marker, score_predictions, timed_rows, write_marker  # noqa: E402


def main() -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Raw item-item kNN baseline from interaction matrix.")
    parser.add_argument("--prepared-dir", type=Path, default=root.parent / "prepare_data" / "checkpoints")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs")
    parser.add_argument("--checkpoint-dir", type=Path, default=root / "checkpoints")
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--run-name", type=str, default="", help="Optional run folder name (default: raw_k<K>).")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    prep = args.prepared_dir.resolve()
    run_name = args.run_name.strip() or f"raw_k{args.k}"
    out_dir = args.output_dir.resolve() / run_name
    cp_dir = args.checkpoint_dir.resolve() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cp_dir.mkdir(parents=True, exist_ok=True)
    final_csv = out_dir / "raw_knn_metrics.csv"
    if args.resume and read_marker(cp_dir, "train_eval") and final_csv.is_file():
        print("[raw_knn] resume: nothing to do")
        return 0

    train = pd.read_parquet(prep / "train_ratings.parquet")
    test_seen = pd.read_parquet(prep / "test_seen_ratings.parquet")
    test_unseen = pd.read_parquet(prep / "test_unseen_ratings.parquet")
    n_users_train = int(train["user_idx"].max()) + 1
    n_items = int(max(train["item_idx"].max(), test_seen["item_idx"].max(), test_unseen["item_idx"].max())) + 1

    train_mat = csr_matrix(
        (train["rating"].to_numpy(dtype=np.float64), (train["user_idx"].to_numpy(dtype=np.int32), train["item_idx"].to_numpy(dtype=np.int32))),
        shape=(n_users_train, n_items),
    )
    item_user = normalize(train_mat.T.tocsr(), norm="l2", axis=1)
    global_mean = float(train["rating"].mean())

    seen_by_user: dict[int, list[tuple[int, float]]] = {}
    for row in test_seen[["user_idx", "item_idx", "rating"]].itertuples(index=False):
        seen_by_user.setdefault(int(row.user_idx), []).append((int(row.item_idx), float(row.rating)))

    def predict_one(r: tuple) -> float:
        user_idx, target_item = int(r[0]), int(r[1])
        seen = seen_by_user.get(user_idx)
        if not seen:
            return global_mean
        cand_items = np.array([x[0] for x in seen], dtype=np.int32)
        cand_ratings = np.array([x[1] for x in seen], dtype=np.float64)
        sims = item_user[cand_items].dot(item_user[target_item].T).toarray().ravel()
        if sims.size == 0:
            return global_mean
        top = np.argsort(-sims)[: args.k]
        w = sims[top]
        if np.allclose(w.sum(), 0.0):
            return float(cand_ratings[top].mean())
        return float(np.dot(w, cand_ratings[top]) / np.abs(w).sum())

    rows = list(test_unseen[["user_idx", "item_idx"]].itertuples(index=False, name=None))
    preds, elapsed = timed_rows(predict_one, rows, warmup=20)
    eval_df = test_unseen.copy()
    eval_df["pred_rating"] = preds
    metrics = score_predictions(eval_df)
    metrics["model"] = "raw_item_item_knn"
    metrics["k"] = args.k
    metrics["run_name"] = run_name
    metrics["prediction_seconds"] = elapsed
    metrics["rows_per_second"] = float(len(rows) / elapsed) if elapsed > 0 else 0.0

    pd.DataFrame([metrics]).to_csv(final_csv, index=False)
    eval_df[["playlist_id", "track_uri", "rating", "pred_rating"]].head(2000).to_csv(out_dir / "raw_knn_example_predictions.csv", index=False)
    write_marker(cp_dir, "train_eval", metrics)
    print("[raw_knn] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
