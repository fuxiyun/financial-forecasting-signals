from __future__ import annotations
from typing import List, Tuple
import numpy as np
import pandas as pd

def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_return"] = np.log(df["close"]).diff()
    df["return"] = df["close"].pct_change()
    for window in [5, 15, 30, 60]:
        df[f"ma_{window}"] = df["close"].rolling(window).mean()
        df[f"std_{window}"] = df["close"].rolling(window).std()
    df["vol_ma_20"] = df["volume"].rolling(20).mean()
    df["vol_std_20"] = df["volume"].rolling(20).std()
    return df.dropna()

def build_supervised_dataset(df: pd.DataFrame, feature_cols: List[str], target_col: str,
                             lookback: int = 30, horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    data = df[feature_cols + [target_col]].values
    num_features = len(feature_cols)
    X_list, y_list = [], []
    for i in range(lookback, len(data) - horizon + 1):
        X_window = data[i - lookback:i, :num_features]
        y_value = data[i + horizon - 1, -1]
        X_list.append(X_window)
        y_list.append(y_value)
    return np.stack(X_list), np.array(y_list)
