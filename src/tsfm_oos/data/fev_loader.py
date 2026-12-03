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


def _cutoff_index(timestamps, cutoff) -> int:
    """Use the same cutoff semantics as FEV."""
    if isinstance(cutoff, (int, np.integer)):
        index = int(cutoff)
        if index < 0:
            index += len(timestamps)
        return int(np.clip(index, 0, len(timestamps)))

    ts = pd.to_datetime(timestamps).to_numpy(
        dtype="datetime64[ns]"
    )
    cutoff_ts = np.datetime64(
        pd.Timestamp(cutoff).to_datetime64(), "ns"
    )
    return int(np.searchsorted(ts, cutoff_ts, side="right"))


def load_fev_task_windows(
    task_config: dict[str, Any],
    max_windows: int = 0,
    context_length: int = 2048,
    max_series_per_window: int = 0,
) -> list[TaskWindow]:

    import fev

    cfg = dict(task_config)
    task = fev.Task(**cfg)

    dataset_name = str(
        cfg.get("task_name")
        or cfg.get("dataset_config")
        or "dataset"
    )

    target_cfg = cfg.get("target", "target")
    target_columns = (
        target_cfg if isinstance(target_cfg, list)
        else [target_cfg]
    )

    id_column = cfg.get("id_column", "id")
    timestamp_column = cfg.get("timestamp_column", "timestamp")
    seasonality = int(cfg.get("seasonality", 1))
    min_context_length = int(cfg.get("min_context_length", 1))

    # Load original, unsliced sequences.
    full_dataset = task.load_full_dataset()

    output: list[TaskWindow] = []

    for window_idx, window in enumerate(task.iter_windows()):

        if max_windows > 0 and window_idx >= max_windows:
            break

        cutoff = window.cutoff
        horizon = int(window.horizon)

        records: list[SeriesRecord] = []

        for row in full_dataset:

            item_id = str(row[id_column])

            timestamps_full = pd.to_datetime(
                np.asarray(row[timestamp_column])
            ).to_numpy(dtype="datetime64[ns]")

            cutoff_idx = _cutoff_index(
                timestamps_full, cutoff
            )

            future_end = cutoff_idx + horizon

            if (
                cutoff_idx < min_context_length
                or future_end > len(timestamps_full)
            ):
                continue

            context_start = (
                max(0, cutoff_idx - context_length)
                if context_length > 0
                else 0
            )

            timestamps = timestamps_full[
                context_start:cutoff_idx
            ]

            for target_name in target_columns:

                if target_name not in row:
                    continue

                values_full = _float_array(row[target_name])

                if len(values_full) != len(timestamps_full):
                    raise ValueError(
                        f"Original FEV sequence mismatch: "
                        f"{item_id}/{target_name}, "
                        f"timestamps={len(timestamps_full)}, "
                        f"target={len(values_full)}"
                    )

                context_raw = values_full[
                    context_start:cutoff_idx
                ]

                truth = values_full[
                    cutoff_idx:future_end
                ].astype(np.float32)

                context = _clean_context(context_raw)

                if context is None or context.size < 8:
                    continue

                if timestamps.size != context.size:
                    raise ValueError(
                        f"Aligned context mismatch: "
                        f"{item_id}/{target_name}"
                    )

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
