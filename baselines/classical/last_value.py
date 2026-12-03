import numpy as np
from baselines.common import Forecast

class LastValueAdapter:
    name = "last_value"
    model_id = "persistence"

    def __init__(self, **kwargs):
        pass

    def predict_batch(self, records, horizon: int, batch_size: int = 4):
        forecasts = {}
        for record in records:
            value = float(record.context[-1])
            point = np.full(horizon, value, dtype=np.float32)
            forecasts[record.series_id] = Forecast(point.copy(), point.copy(), point.copy())
        return forecasts

    def close(self):
        pass
