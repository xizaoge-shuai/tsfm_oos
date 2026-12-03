from __future__ import annotations

import gc
import numpy as np

from baselines.common import Forecast


class TiRex2Adapter:
    name = "tirex2"
    model_id = "NX-AI/TiRex2"

    def __init__(self, device: str = "cuda", **kwargs):
        import torch
        from tirex2 import load_model
        self.torch = torch
        self.model = load_model(self.model_id, device=device)

    def predict_batch(self, records, horizon: int, batch_size: int = 4):
        import torch
        from tirex2 import TimeseriesType

        inputs = []
        for record in records:
            target = torch.as_tensor(
                record.context, dtype=torch.float32
            ).unsqueeze(0)
            inputs.append(
                TimeseriesType(
                    target=target,
                    past_covariates=None,
                    future_covariates=None,
                )
            )

        raw_outputs = self.model.forecast(
            inputs,
            prediction_length=horizon,
            output_type="numpy",
        )

        forecasts = {}
        for record, raw in zip(records, raw_outputs):
            values = np.asarray(raw)
            if values.ndim == 3:
                quantiles = values[0]
            elif values.ndim == 2:
                quantiles = values
            else:
                raise ValueError(f"Unexpected TiRex-2 output shape: {values.shape}")

            if quantiles.shape[0] < 9 and quantiles.shape[1] >= 9:
                quantiles = quantiles.T
            if quantiles.shape[0] < 9:
                raise ValueError(f"TiRex-2 returned fewer than 9 quantiles: {quantiles.shape}")

            forecasts[record.series_id] = Forecast(
                q10=np.asarray(quantiles[0]).reshape(-1)[:horizon],
                q50=np.asarray(quantiles[4]).reshape(-1)[:horizon],
                q90=np.asarray(quantiles[8]).reshape(-1)[:horizon],
            )

        if len(forecasts) != len(records):
            raise RuntimeError("TiRex-2 returned an unexpected number of forecasts.")
        return forecasts

    def close(self):
        self.model = None
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
