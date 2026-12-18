"""5 Unified PyTorch DL Classification Baselines (CNN1D, Transformer1D, Spectral_MLP, ResNet1D, BiGRU).
Fixed SNV + train-only StandardScaler, AdamW, max 120 epochs, patience 15 on train-only val split.
"""
from __future__ import annotations

import copy
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

from cls_space import SpectralPreprocessor

DL_METHODS = ["CNN1D", "Transformer1D", "Spectral_MLP", "ResNet1D", "BiGRU"]


class _CNN1D(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x.unsqueeze(1)).squeeze(-1)
        return self.head(h)


class _ResBlock1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=3, padding=1), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, kernel_size=3, padding=1), nn.BatchNorm1d(ch),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class _ResNet1D(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3), nn.BatchNorm1d(64), nn.ReLU())
        self.blocks = nn.Sequential(_ResBlock1D(64), _ResBlock1D(64), _ResBlock1D(64))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(self.blocks(self.stem(x.unsqueeze(1)))).squeeze(-1)
        return self.head(h)


class _SpectralMLP(nn.Module):
    def __init__(self, n_features: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Transformer1D(nn.Module):
    def __init__(self, n_features: int, n_classes: int, patch: int = 16, d_model: int = 64):
        super().__init__()
        self.patch = max(4, min(patch, n_features // 4))
        self.proj = nn.Conv1d(1, d_model, kernel_size=self.patch, stride=self.patch)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.proj(x.unsqueeze(1)).transpose(1, 2)
        h = self.enc(tok).mean(dim=1)
        return self.head(h)


class _BiGRU(nn.Module):
    def __init__(self, n_features: int, n_classes: int, patch: int = 16):
        super().__init__()
        self.patch = max(4, min(patch, n_features // 4))
        self.down = nn.Conv1d(1, 32, kernel_size=self.patch, stride=self.patch)
        self.gru = nn.GRU(32, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.down(x.unsqueeze(1)).transpose(1, 2)
        out, _ = self.gru(seq)
        return self.head(out.mean(dim=1))


def _build_dl_model(method: str, n_features: int, n_classes: int) -> nn.Module:
    if method == "CNN1D":
        return _CNN1D(n_classes)
    if method == "ResNet1D":
        return _ResNet1D(n_classes)
    if method == "Spectral_MLP":
        return _SpectralMLP(n_features, n_classes)
    if method == "Transformer1D":
        return _Transformer1D(n_features, n_classes)
    if method == "BiGRU":
        return _BiGRU(n_features, n_classes)
    raise ValueError(f"Unknown DL method: {method}")


def run_dl_baseline_fold(
    method: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
    max_epochs: int = 120,
    patience: int = 15,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    le = LabelEncoder()
    y_tr_enc = le.fit_transform(y_train)
    n_classes = len(le.classes_)

    # Train-only stratified validation split for early stopping
    val_size = max(n_classes, int(round(0.2 * len(y_tr_enc))))
    if len(y_tr_enc) - val_size < n_classes:
        tr_idx = np.arange(len(y_tr_enc))
        va_idx = np.arange(len(y_tr_enc))
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
        tr_idx, va_idx = next(sss.split(np.zeros(len(y_tr_enc)), y_tr_enc))

    prep = SpectralPreprocessor(method="SNV", scale=True)
    X_tr = prep.fit_transform(X_train[tr_idx])
    X_va = prep.transform(X_train[va_idx])
    X_te = prep.transform(X_test)

    model = _build_dl_model(method, X_tr.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr_enc[tr_idx], dtype=torch.long, device=device)
    X_va_t = torch.tensor(X_va, dtype=torch.float32, device=device)
    y_va_t = torch.tensor(y_tr_enc[va_idx], dtype=torch.long, device=device)
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device=device)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bad = 0
    bs = min(32, max(8, len(tr_idx)))

    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(tr_idx), device=device)
        for i in range(0, len(tr_idx), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = crit(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(crit(model(X_va_t), y_va_t).item())
        if va_loss < best_loss - 1e-6:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(X_te_t).argmax(dim=1).cpu().numpy()
    return le.inverse_transform(preds)
