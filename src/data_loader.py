from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import pandas as pd

@dataclass
class DataConfig:
    data_dir: Path
    symbol: str
    freq: str = "1min"
    start: Optional[str] = None
    end: Optional[str] = None
    tz: Optional[str] = None

class MarketDataLoader:
    """Load and preprocess raw market data (crypto / FX)."""
    def __init__(self, config: DataConfig):
        self.config = config

    def load_raw(self) -> pd.DataFrame:
        file_path = self.config.data_dir / "raw" / f"{self.config.symbol}.csv"
        if not file_path.exists():
            raise FileNotFoundError(f"Raw data file not found: {file_path}")
        df = pd.read_csv(file_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        if self.config.tz:
            df["timestamp"] = df["timestamp"].dt.tz_convert(self.config.tz)
        df = df.set_index("timestamp").sort_index()
        if self.config.start:
            df = df[df.index >= pd.to_datetime(self.config.start)]
        if self.config.end:
            df = df[df.index <= pd.to_datetime(self.config.end)]
        if self.config.freq:
            df = self._resample(df, self.config.freq)
        return df

    @staticmethod
    def _resample(df: pd.DataFrame, freq: str) -> pd.DataFrame:
        ohlc_dict = {"open": "first","high": "max","low": "min","close": "last","volume": "sum"}
        return df.resample(freq).agg(ohlc_dict).dropna()
