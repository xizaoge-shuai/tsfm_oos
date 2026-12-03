import numpy as np
from baselines.common import Forecast

class SeasonalNaiveAdapter:
    name = "seasonal_naive"
    model_id = "seasonal-persistence"

    def __init__(self, **kwargs):
        pass

    def predict_batch(self, records, horizon: int, batch_size: int = 4):
        forecasts = {}
        for record in records:
            lag = int(record.seasonality) if record.seasonality > 0 else 1
            lag = min(lag, record.context.size)
            point = np.resize(record.context[-lag:], horizon).astype(np.float32)
            forecasts[record.series_id] = Forecast(point.copy(), point.copy(), point.copy())
        return forecasts

    def close(self):
        pass
