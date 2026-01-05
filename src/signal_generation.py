from __future__ import annotations
import numpy as np

def generate_signals_from_forecast(forecast_returns: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    signals = np.zeros_like(forecast_returns, dtype=int)
    long_mask = forecast_returns > threshold
    short_mask = forecast_returns < -threshold
    signals[long_mask] = 1
    signals[short_mask] = -1
    return signals
