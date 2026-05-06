#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> int:
    root = Path(__file__).resolve().parent
    output_paths = list((root / "raw_knn" / "outputs").glob("**/raw_knn_metrics.csv"))
    output_paths += list((root / "embed_mf_knn" / "outputs").glob("**/embed_mf_knn_metrics.csv"))
    output_paths += list((root / "embed_cooc_knn" / "outputs").glob("**/embed_cooc_knn_metrics.csv"))
    frames = []
    for p in output_paths:
        df = pd.read_csv(p)
        if "run_name" not in df.columns:
            df["run_name"] = p.parent.name
        frames.append(df)
    if not frames:
        print("No metrics files found yet.")
        return 1
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(["rmse", "prediction_seconds"], ascending=[True, True])
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_dir / "model_comparison.csv", index=False)
    print(f"Wrote {out_dir / 'model_comparison.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
