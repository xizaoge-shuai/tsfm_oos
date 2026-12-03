from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class SeriesRecord:
    dataset: str
    window: int
    series_id: str
    target_name: str
    context: np.ndarray
    truth: np.ndarray
    timestamps: np.ndarray
    seasonality: int


@dataclass
class TaskWindow:
    dataset: str
    window: int
    horizon: int
    seasonality: int
    records: list[SeriesRecord]


def _float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _clean_context(values: np.ndarray) -> np.ndarray | None:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    valid = np.isfinite(values)
    if not valid.any():
        return None
    if not valid.all():
        idx = np.arange(values.size)
        values = np.interp(idx, idx[valid], values[valid])
    return values.astype(np.float32)


def load_fev_task_windows(
    task_config: dict[str, Any],
    max_windows: int = 0,
    context_length: int = 2048,
    max_series_per_window: int = 0,
) -> list[TaskWindow]:
    """Load FEV evaluation windows and flatten target channels to univariate series."""
    import fev

    cfg = dict(task_config)
    task = fev.Task(**cfg)

    dataset_name = str(cfg.get("task_name") or cfg.get("dataset_config") or "dataset")
    target_cfg = cfg.get("target", "target")
    target_columns = target_cfg if isinstance(target_cfg, list) else [target_cfg]
    id_column = cfg.get("id_column", "id")
    timestamp_column = cfg.get("timestamp_column", "timestamp")
    seasonality = int(cfg.get("seasonality", 1))
    horizon = int(cfg["horizon"])

    windows = task.iter_windows()
    output: list[TaskWindow] = []

    for window_idx, window in enumerate(windows):
        if max_windows > 0 and window_idx >= max_windows:
            break

        past_data, _future_known = window.get_input_data()
        ground_truth = window.get_ground_truth()

        past_df = past_data.to_pandas()
        truth_df = ground_truth.to_pandas()
        truth_by_id = {
            str(row[id_column]): row
            for _, row in truth_df.iterrows()
        }

        records: list[SeriesRecord] = []
        for _, past_row in past_df.iterrows():
            item_id = str(past_row[id_column])
            truth_row = truth_by_id.get(item_id)
            if truth_row is None:
                continue

            timestamps = pd.to_datetime(
                np.asarray(past_row[timestamp_column])
            ).to_numpy()
            for target_name in target_columns:
                if target_name not in past_row or target_name not in truth_row:
                    continue

                context = _clean_context(_float_array(past_row[target_name]))
                truth = _float_array(truth_row[target_name]).astype(np.float32)
                if context is None or context.size < 8:
                    continue

                if timestamps.size != context.size:
                    raise ValueError(
                        f"Timestamp/target length mismatch for {item_id}/{target_name}: "
                        f"{timestamps.size} vs {context.size}"
                    )

                if context_length > 0 and context.size > context_length:
                    context = context[-context_length:]
                    timestamps = timestamps[-context_length:]

                records.append(
                    SeriesRecord(
                        dataset=dataset_name,
                        window=window_idx,
                        series_id=f"{item_id}::{target_name}",
                        target_name=str(target_name),
                        context=context,
                        truth=truth,
                        timestamps=timestamps,
                        seasonality=seasonality,
                    )
                )

        records.sort(key=lambda r: r.series_id)
        if max_series_per_window > 0:
            records = records[:max_series_per_window]

        output.append(
            TaskWindow(
                dataset=dataset_name,
                window=window_idx,
                horizon=horizon,
                seasonality=seasonality,
                records=records,
            )
        )

    return output
