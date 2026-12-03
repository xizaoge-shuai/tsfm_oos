from __future__ import annotations

import gc
import numpy as np

from baselines.common import Forecast


class Chronos2Adapter:
    name = "chronos2"
    model_id = "amazon/chronos-2"

    def __init__(self, device: str = "cuda", **kwargs):
        from chronos import Chronos2Pipeline
        device_map = "cuda" if device.startswith("cuda") else "cpu"
        self.pipeline = Chronos2Pipeline.from_pretrained(
            self.model_id,
            device_map=device_map,
        )

    def predict_batch(self, records, horizon: int, batch_size: int = 4):
        import pandas as pd

        frames = []
        for record in records:
            timestamps = pd.to_datetime(record.timestamps)
            frames.append(
                pd.DataFrame(
                    {
                        "item_id": record.series_id,
                        "timestamp": timestamps,
                        "target": np.asarray(record.context, dtype=np.float32),
                    }
                )
            )
        context_df = pd.concat(frames, ignore_index=True)

        prediction_df = self.pipeline.predict_df(
            context_df,
            prediction_length=horizon,
            quantile_levels=[0.1, 0.5, 0.9],
            id_column="item_id",
            timestamp_column="timestamp",
            target="target",
        )
        if "item_id" not in prediction_df.columns:
            raise RuntimeError(
                "Chronos-2 predict_df output lacks item_id; "
                f"columns={prediction_df.columns.tolist()}"
            )

        def read_quantile(group, level):
            for column in (str(level), f"{level:.1f}", level):
                if column in group.columns:
                    return group[column].to_numpy(dtype=np.float32)
            return None

        forecasts = {}
        for series_id, group in prediction_df.groupby("item_id", sort=False):
            group = group.sort_values("timestamp")
            q10 = read_quantile(group, 0.1)
            q50 = read_quantile(group, 0.5)
            q90 = read_quantile(group, 0.9)

            if q50 is None and "predictions" in group.columns:
                q50 = group["predictions"].to_numpy(dtype=np.float32)
            if q50 is None:
                raise RuntimeError(
                    "Chronos-2 output lacks median forecast; "
                    f"columns={group.columns.tolist()}"
                )
            if q10 is None:
                q10 = q50.copy()
            if q90 is None:
                q90 = q50.copy()

            forecasts[str(series_id)] = Forecast(
                q10=np.asarray(q10).reshape(-1)[:horizon],
                q50=np.asarray(q50).reshape(-1)[:horizon],
                q90=np.asarray(q90).reshape(-1)[:horizon],
            )

        missing = [
            record.series_id for record in records
            if record.series_id not in forecasts
        ]
        if missing:
            raise RuntimeError(
                f"Chronos-2 omitted {len(missing)} series; first={missing[:3]}"
            )
        return forecasts

    def close(self):
        self.pipeline = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
