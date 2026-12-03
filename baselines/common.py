from dataclasses import dataclass
import numpy as np

@dataclass
class Forecast:
    q10: np.ndarray
    q50: np.ndarray
    q90: np.ndarray
