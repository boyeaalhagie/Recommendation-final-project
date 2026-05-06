#!/usr/bin/env python3
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def marker_path(checkpoint_dir: Path, name: str) -> Path:
    return checkpoint_dir / f"done_{name}.json"


def read_marker(checkpoint_dir: Path, name: str) -> dict | None:
    p = marker_path(checkpoint_dir, name)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def write_marker(checkpoint_dir: Path, name: str, payload: dict) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    marker_path(checkpoint_dir, name).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def score_predictions(df: pd.DataFrame, y_col: str = "rating", pred_col: str = "pred_rating") -> dict:
    y_true = df[y_col].to_numpy(dtype=np.float64)
    y_pred = df[pred_col].to_numpy(dtype=np.float64)
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "n_rows": int(len(df)),
    }


def timed_rows(fn, rows: Iterable[tuple], warmup: int = 10) -> tuple[np.ndarray, float]:
    rows_list = list(rows)
    if not rows_list:
        return np.array([], dtype=np.float64), 0.0
    for r in rows_list[:warmup]:
        fn(r)
    preds = []
    start = time.perf_counter()
    for r in rows_list:
        preds.append(fn(r))
    elapsed = time.perf_counter() - start
    return np.array(preds, dtype=np.float64), elapsed
