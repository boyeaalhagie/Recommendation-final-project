#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import read_marker, write_marker  # noqa: E402


def load_interactions(data_dir: Path, max_slices: int | None) -> pd.DataFrame:
    files = sorted(data_dir.glob("mpd.slice.*.json"))
    if max_slices is not None:
        files = files[:max_slices]
    rows = []
    for p in files:
        payload = json.loads(p.read_text(encoding="utf-8"))
        for pl in payload["playlists"]:
            pid = int(pl["pid"])
            n_tracks = max(int(pl.get("num_tracks", len(pl["tracks"]))), 1)
            denom = max(n_tracks - 1, 1)
            for t in pl["tracks"]:
                pos = int(t["pos"])
                rating = 1.0 - (pos / denom)
                rows.append((pid, t["track_uri"], rating))
    return pd.DataFrame(rows, columns=["playlist_id", "track_uri", "rating"])


def main() -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Prepare MPD interactions and split tables.")
    parser.add_argument("--data-dir", type=Path, default=root.parent.parent / "spotify_million_playlist_dataset" / "data")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs")
    parser.add_argument("--checkpoint-dir", type=Path, default=root / "checkpoints")
    parser.add_argument("--max-slices", type=int, default=30, help="Use first N MPD slices for manageable local experiments.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    cp_dir = args.checkpoint_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cp_dir.mkdir(parents=True, exist_ok=True)

    p_interactions = cp_dir / "interactions.parquet"
    p_train = cp_dir / "train_ratings.parquet"
    p_seen = cp_dir / "test_seen_ratings.parquet"
    p_unseen = cp_dir / "test_unseen_ratings.parquet"
    p_users = cp_dir / "user_map.parquet"
    p_items = cp_dir / "item_map.parquet"

    if args.resume and read_marker(cp_dir, "prepare") and all(p.is_file() for p in [p_interactions, p_train, p_seen, p_unseen, p_users, p_items]):
        print("[prepare_data] resume: nothing to do")
        return 0

    print("[prepare_data] loading MPD interactions ...", flush=True)
    interactions = load_interactions(args.data_dir.resolve(), args.max_slices)
    user_counts = interactions.groupby("playlist_id").size()
    interactions = interactions[interactions["playlist_id"].isin(user_counts[user_counts >= 5].index)].copy()
    interactions.drop_duplicates(["playlist_id", "track_uri"], inplace=True)

    item_counts = interactions.groupby("track_uri").size().sort_values(ascending=False)
    top_items = item_counts.head(80000).index
    interactions = interactions[interactions["track_uri"].isin(top_items)].copy()

    users = sorted(interactions["playlist_id"].unique())
    items = sorted(interactions["track_uri"].unique())
    user_map = pd.DataFrame({"playlist_id": users, "user_idx": np.arange(len(users), dtype=np.int32)})
    item_map = pd.DataFrame({"track_uri": items, "item_idx": np.arange(len(items), dtype=np.int32)})
    interactions = interactions.merge(user_map, on="playlist_id", how="left").merge(item_map, on="track_uri", how="left")

    n = len(interactions)
    X_dummy = np.ones((n, 1))
    y_dummy = np.ones((n, 1))
    groups = interactions["user_idx"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=args.random_state)
    train_idx, test_idx = next(splitter.split(X_dummy, y_dummy, groups=groups))
    train_df = interactions.iloc[train_idx].copy()
    test_df = interactions.iloc[test_idx].copy()

    valid = test_df.groupby("user_idx").size()
    test_df = test_df[test_df["user_idx"].isin(valid[valid >= 2].index)].copy()
    seen_idx, unseen_idx = train_test_split(
        np.arange(len(test_df)),
        test_size=0.25,
        random_state=args.random_state,
        stratify=test_df["user_idx"].to_numpy(),
    )
    test_seen_df = test_df.iloc[seen_idx].copy()
    test_unseen_df = test_df.iloc[unseen_idx].copy()

    interactions.to_parquet(p_interactions, index=False)
    train_df.to_parquet(p_train, index=False)
    test_seen_df.to_parquet(p_seen, index=False)
    test_unseen_df.to_parquet(p_unseen, index=False)
    user_map.to_parquet(p_users, index=False)
    item_map.to_parquet(p_items, index=False)

    split_summary = pd.DataFrame(
        [
            {"table": "interactions", "rows": len(interactions)},
            {"table": "train", "rows": len(train_df)},
            {"table": "test_seen", "rows": len(test_seen_df)},
            {"table": "test_unseen", "rows": len(test_unseen_df)},
            {"table": "n_users", "rows": len(user_map)},
            {"table": "n_items", "rows": len(item_map)},
        ]
    )
    split_summary.to_csv(out_dir / "split_summary.csv", index=False)
    write_marker(
        cp_dir,
        "prepare",
        {
            "random_state": args.random_state,
            "max_slices": args.max_slices,
            "n_users": int(len(user_map)),
            "n_items": int(len(item_map)),
        },
    )
    print("[prepare_data] wrote checkpoints and split summary", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
