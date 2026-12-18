"""Five deep-learning baselines for 1-D spectra (PyTorch 2.x).

CNN1D, Transformer1D (lightweight patch transformer), Spectral_MLP, ResNet1D, BiGRU.

Protocol (identical for every DL model and every block):
  * fixed SNV + StandardScaler fitted on training rows only (preprocessing.FixedPreprocessor);
  * regression -> MSE on a train-only standardised target; classification -> CrossEntropy;
  * the epoch budget is chosen by early stopping on a TRAIN-ONLY validation split (the first
    inner fold, exactly as in the v2 suite); the network is then re-trained from the same seed
    on the complete training set for the selected number of epochs and applied to the test rows;
  * fixed seeds, deterministic algorithms (warn-only), automatic cuda:0 / CPU selection.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from preprocessing import PREPROCESSING_ID, FixedPreprocessor

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

DL_METHODS = ("CNN1D", "Transformer1D", "Spectral_MLP", "ResNet1D", "BiGRU")
MAX_EPOCHS, PATIENCE, BATCH = 120, 15, 32
LR = {"CNN1D": 1e-3, "Transformer1D": 5e-4, "Spectral_MLP": 1e-3, "ResNet1D": 1e-3, "BiGRU": 1e-3}
WEIGHT_DECAY = 1e-3

_RUNTIME = {}


def get_runtime(device="auto", threads=None):
    """Return (torch, device, identity). Picks cuda:0 automatically when available."""
    key = (device, threads)
    if key in _RUNTIME:
        return _RUNTIME[key]
    import torch
    if device in (None, "", "auto"):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda:0")
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:  # very old torch
        torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if dev.type == "cuda":
        # flash / memory-efficient attention kernels are non-deterministic in backward -> use the math kernel
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        except AttributeError:
            pass
    if threads:
        torch.set_num_threads(max(1, int(threads)))
    ident = dict(torch=str(torch.__version__), device=str(dev),
                 hardware=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
                 cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version() if dev.type == "cuda" else None)
    _RUNTIME[key] = (torch, dev, ident)
    return _RUNTIME[key]


_NETS = {}


def _define(torch):
    if _NETS:
        return _NETS
    nn = torch.nn
    F = torch.nn.functional

    class CNN1D(nn.Module):
        def __init__(self, L, n_out):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv1d(1, 16, 5, padding=2), nn.BatchNorm1d(16), nn.ReLU(),
                nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
                nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.head = nn.Linear(64, n_out)

        def forward(self, x):
            return self.head(self.body(x.unsqueeze(1)))

    class SpectralMLP(nn.Module):
        def __init__(self, L, n_out):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(L, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.2),
                                     nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.2),
                                     nn.Linear(64, n_out))

        def forward(self, x):
            return self.net(x)

    class ResBlock(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.c1 = nn.Conv1d(cin, cout, 3, stride=stride, padding=1, bias=False)
            self.b1 = nn.BatchNorm1d(cout)
            self.c2 = nn.Conv1d(cout, cout, 3, padding=1, bias=False)
            self.b2 = nn.BatchNorm1d(cout)
            self.short = (nn.Identity() if cin == cout and stride == 1 else
                          nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm1d(cout)))

        def forward(self, x):
            h = F.relu(self.b1(self.c1(x)))
            h = self.b2(self.c2(h))
            return F.relu(h + self.short(x))

    class ResNet1D(nn.Module):
        def __init__(self, L, n_out):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv1d(1, 32, 7, padding=3, bias=False), nn.BatchNorm1d(32), nn.ReLU())
            self.blocks = nn.Sequential(ResBlock(32, 32, 1), ResBlock(32, 64, 2), ResBlock(64, 128, 2))
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.head = nn.Linear(128, n_out)

        def forward(self, x):
            h = self.blocks(self.stem(x.unsqueeze(1)))
            return self.head(self.pool(h).flatten(1))

    def _patchify(x, patch, tokens):
        pad = tokens * patch - x.shape[1]
        if pad:
            x = F.pad(x, (0, pad))
        return x.reshape(x.shape[0], tokens, patch)

    class Transformer1D(nn.Module):
        """Lightweight spectral transformer: non-overlapping patches (<=64 tokens), 2 pre-LN layers."""

        def __init__(self, L, n_out, d_model=64, heads=4, layers=2, max_tokens=64):
            super().__init__()
            self.patch = max(1, math.ceil(L / max_tokens))
            self.tokens = math.ceil(L / self.patch)
            self.embed = nn.Linear(self.patch, d_model)
            self.pos = nn.Parameter(torch.zeros(1, self.tokens, d_model))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=0.1,
                                               batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, n_out)

        def forward(self, x):
            h = self.embed(_patchify(x, self.patch, self.tokens)) + self.pos
            h = self.norm(self.encoder(h))
            return self.head(h.mean(dim=1))

    class BiGRU(nn.Module):
        """Bidirectional GRU over patch tokens (<=128 steps), mean+max pooled."""

        def __init__(self, L, n_out, hidden=64, max_tokens=128):
            super().__init__()
            self.patch = max(1, math.ceil(L / max_tokens))
            self.tokens = math.ceil(L / self.patch)
            self.embed = nn.Linear(self.patch, 32)
            self.gru = nn.GRU(32, hidden, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Linear(4 * hidden, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, n_out))

        def forward(self, x):
            h, _ = self.gru(self.embed(_patchify(x, self.patch, self.tokens)))
            return self.head(torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1))

    _NETS.update(CNN1D=CNN1D, Transformer1D=Transformer1D, Spectral_MLP=SpectralMLP,
                 ResNet1D=ResNet1D, BiGRU=BiGRU)
    return _NETS


def build_network(torch, method, n_features, n_out):
    nets = _define(torch)
    if method not in nets:
        raise ValueError(f"Unknown DL method {method}")
    return nets[method](n_features, n_out)


def fit_predict_dl(method, task, x_train, y_train, x_test, inner, seed, runtime,
                   max_epochs=MAX_EPOCHS, patience=PATIENCE, batch=BATCH):
    torch, device, _ = runtime
    t0 = time.time()
    nn = torch.nn
    x_train = np.asarray(x_train, float)
    x_test = np.asarray(x_test, float)
    regression = task == "regression"
    if regression:
        y_all = np.asarray(y_train, float)
        classes = None
        n_out = 1
    else:
        labels = np.asarray(y_train).astype(str)
        classes = np.unique(labels)                    # training labels only
        y_all = np.searchsorted(classes, labels)
        n_out = len(classes)
    if not inner:
        raise ValueError("A train-only inner split is required for early stopping")
    tr, va = map(list, inner[0])

    def tensor(a, dtype=torch.float32):
        return torch.as_tensor(np.asarray(a), dtype=dtype, device=device)

    def targets(idx, mu, sd):
        if regression:
            return tensor((y_all[idx] - mu) / sd)
        return tensor(y_all[idx], dtype=torch.long)

    loss_fn = nn.MSELoss() if regression else nn.CrossEntropyLoss()

    def out_of(model, x):
        o = model(x)
        return o.reshape(-1) if regression else o

    def train(x, y, epochs, valid=None):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        gen = torch.Generator().manual_seed(seed)
        model = build_network(torch, method, x.shape[1], n_out).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR[method], weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        best, best_epoch, curve = math.inf, 1, []
        for ep in range(1, epochs + 1):
            model.train()
            for idx in torch.randperm(len(x), generator=gen).split(batch):
                if len(x) > 1 and len(idx) == 1:
                    continue  # BatchNorm cannot train on a single-sample tail batch (same rule as v2)
                idx = idx.to(device)
                opt.zero_grad(set_to_none=True)
                value = loss_fn(out_of(model, x[idx]), y[idx])
                if not torch.isfinite(value):
                    raise FloatingPointError(f"Non-finite training loss in {method}")
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
            if valid is not None:
                model.eval()
                with torch.no_grad():
                    e = float(loss_fn(out_of(model, valid[0]), valid[1]).item())
                if not math.isfinite(e):
                    raise FloatingPointError("Non-finite early-stopping loss")
                curve.append(e)
                if e < best:
                    best, best_epoch = e, ep
                if ep - best_epoch >= patience:
                    break
        model.eval()
        return model, best_epoch, curve

    # 1) early stopping on a train-only validation split
    prep = FixedPreprocessor().fit(x_train[tr])
    mu, sd = (float(y_all[tr].mean()), float(y_all[tr].std())) if regression else (0.0, 1.0)
    if regression and not sd > 0:
        sd = 1.0
    _, chosen, curve = train(tensor(prep.transform(x_train[tr])), targets(tr, mu, sd), max_epochs,
                             (tensor(prep.transform(x_train[va])), targets(va, mu, sd)))
    # 2) refit on the full training set for the selected epochs
    prep = FixedPreprocessor().fit(x_train)
    full = list(range(len(x_train)))
    mu, sd = (float(y_all.mean()), float(y_all.std())) if regression else (0.0, 1.0)
    if regression and not sd > 0:
        sd = 1.0
    model, _, _ = train(tensor(prep.transform(x_train)), targets(full, mu, sd), chosen)
    outs = []
    with torch.no_grad():
        xt = prep.transform(x_test)
        for s in range(0, len(xt), 256):
            outs.append(out_of(model, tensor(xt[s:s + 256])).detach().cpu().numpy())
    raw = np.concatenate(outs, axis=0) if outs else np.zeros((0,))
    if regression:
        pred = raw.astype(float).reshape(-1) * sd + mu
        if not np.isfinite(pred).all():
            raise FloatingPointError(f"Non-finite test predictions from {method}")
        pred = [float(v) for v in pred]
    else:
        pred = [str(classes[i]) for i in np.argmax(raw, axis=1)]
    details = dict(selected=dict(epochs=int(chosen), epochs_limit=max_epochs, patience=patience, batch=batch,
                                 lr=LR[method], weight_decay=WEIGHT_DECAY),
                   inner_validation_loss=[round(v, 6) for v in curve], preprocessing=PREPROCESSING_ID,
                   loss="MSE(standardised y)" if regression else "CrossEntropy",
                   device=str(device), seconds=round(time.time() - t0, 3))
    return pred, details
