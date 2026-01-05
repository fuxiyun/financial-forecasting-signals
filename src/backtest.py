from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd

@dataclass
class BacktestConfig:
    transaction_cost: float = 0.0005
    slippage: float = 0.0

def simple_backtest(price_returns: np.ndarray, signals: np.ndarray,
                    config: BacktestConfig) -> Dict[str, np.ndarray | float]:
    if len(price_returns) != len(signals):
        raise ValueError("price_returns and signals must have same length")
    price_returns = np.asarray(price_returns)
    signals = np.asarray(signals)
    shifted_signals = np.roll(signals, 1)
    shifted_signals[0] = 0
    strat_ret = shifted_signals * price_returns
    position_change = np.abs(np.diff(shifted_signals, prepend=0))
    costs = position_change * config.transaction_cost
    net_returns = strat_ret - costs
    equity_curve = (1.0 + net_returns).cumprod()
    return {"returns": net_returns, "equity_curve": equity_curve,
            "final_return": float(equity_curve[-1] - 1.0)}
