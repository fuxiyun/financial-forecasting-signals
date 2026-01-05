from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Literal
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from .models.lstm_model import LSTMForecaster
from .models.timesnet_model import TimesNet

ModelType = Literal["lstm", "timesnet"]

@dataclass
class TrainConfig:
    model_type: ModelType
    input_size: int
    batch_size: int = 64
    lr: float = 1e-3
    epochs: int = 20
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

class ForecasterTrainer:
    def __init__(self, config: TrainConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.model = self._build_model().to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        self.criterion = torch.nn.MSELoss()

    def _build_model(self) -> torch.nn.Module:
        if self.config.model_type == "lstm":
            return LSTMForecaster(input_size=self.config.input_size)
        elif self.config.model_type == "timesnet":
            return TimesNet(input_size=self.config.input_size)
        raise ValueError(f"Unknown model_type: {self.config.model_type}")

    def create_dataloader(self, X: np.ndarray, y: np.ndarray, shuffle: bool = True) -> DataLoader:
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32)
        dataset = TensorDataset(X_tensor, y_tensor)
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=shuffle)

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> Dict[str, list]:
        train_loader = self.create_dataloader(X_train, y_train, shuffle=True)
        val_loader = self.create_dataloader(X_val, y_val, shuffle=False) if X_val is not None else None
        history = {"train_loss": [], "val_loss": []}
        for epoch in range(1, self.config.epochs + 1):
            self.model.train()
            train_losses = []
            for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                self.optimizer.zero_grad()
                preds = self.model(X_batch)
                loss = self.criterion(preds, y_batch)
                loss.backward()
                self.optimizer.step()
                train_losses.append(loss.item())
            avg_train_loss = float(np.mean(train_losses))
            history["train_loss"].append(avg_train_loss)
        return history

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        return self.model(X_tensor).cpu().numpy()
