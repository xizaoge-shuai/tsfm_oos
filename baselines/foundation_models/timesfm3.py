from __future__ import annotations

import gc
import numpy as np

from baselines.common import Forecast


class TimesFM3Adapter:
    name = "timesfm3"
    model_id = "google/timesfm-3.0-pytorch"

    def __init__(self, device: str = "cuda", batch_size: int = 4, **kwargs):
        from timesfm3 import ModelConfig, TimesFM3Evaluator

        config = ModelConfig(
            checkpoint_path=self.model_id,
            per_core_batch_size=batch_size,
            device=device,
        )
        self.model = TimesFM3Evaluator(config)

    def predict_batch(self, records, horizon: int, batch_size: int = 4):
        contexts = [
            np.asarray(record.context, dtype=np.float32)
            for record in records
        ]
        outputs = list(
            self.model.predict_batch(
                contexts=contexts,
                horizon=horizon,
                return_quantiles=True,
                use_symmetric_averaging=True,
                make_positive=False,
                sort_quantiles=True,
                use_znorm=False,
                padding_mode="none",
                univariate=True,
            )
        )
        if len(outputs) != len(records):
            raise RuntimeError(
                f"TimesFM3 returned {len(outputs)} outputs for {len(records)} series"
            )

        forecasts = {}
        for record, output in zip(records, outputs):
            quantiles = np.asarray(output.quantiles)
            quantiles = np.squeeze(quantiles)
            if quantiles.ndim != 2:
                raise ValueError(
                    f"Unexpected TimesFM3 quantile shape: {quantiles.shape}"
                )
            # TimesFM3 returns [horizon, quantile_count] for univariate inputs.
            if quantiles.shape[0] < horizon and quantiles.shape[1] >= horizon:
                quantiles = quantiles.T
            if quantiles.shape[0] < horizon or quantiles.shape[1] < 9:
                raise ValueError(
                    f"Unexpected TimesFM3 quantile shape: {quantiles.shape}"
                )

            forecasts[record.series_id] = Forecast(
                q10=quantiles[:horizon, 0].copy(),
                q50=quantiles[:horizon, 4].copy(),
                q90=quantiles[:horizon, 8].copy(),
            )
        return forecasts

    def close(self):
        self.model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
