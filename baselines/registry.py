def create_adapter(name: str, device: str = "cuda", batch_size: int = 4):
    key = name.strip().lower()
    if key == "last_value":
        from baselines.classical.last_value import LastValueAdapter
        return LastValueAdapter()
    if key == "seasonal_naive":
        from baselines.classical.seasonal_naive import SeasonalNaiveAdapter
        return SeasonalNaiveAdapter()
    if key == "tirex2":
        from baselines.foundation_models.tirex2 import TiRex2Adapter
        return TiRex2Adapter(device=device)
    if key == "timesfm3":
        from baselines.foundation_models.timesfm3 import TimesFM3Adapter
        return TimesFM3Adapter(device=device, batch_size=batch_size)
    if key == "chronos2":
        from baselines.foundation_models.chronos2 import Chronos2Adapter
        return Chronos2Adapter(device=device)
    raise ValueError(
        f"Unknown model {name!r}; expected last_value, seasonal_naive, "
        "tirex2, timesfm3 or chronos2."
    )
