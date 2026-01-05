from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict
import numpy as np

def train_val_split(X: np.ndarray, y: np.ndarray, val_ratio: float = 0.2) -> Dict[str, np.ndarray]:
    n = len(X)
    n_val = int(n * val_ratio)
    return {
        "X_train": X[: n - n_val],
        "y_train": y[: n - n_val],
        "X_val": X[n - n_val :],
        "y_val": y[n - n_val :],
    }

def save_json(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
