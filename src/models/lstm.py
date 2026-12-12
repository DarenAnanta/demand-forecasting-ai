"""Global sequence-to-vector LSTM (Hochreiter & Schmidhuber, 1997).

Design (v2, see DECISION_LOG D-024):

* Each sample is the window of the last ``input_window`` days of one SKU,
  scaled by ``s = 1 + mean(window)`` (DeepAR-style, Salinas et al., 2020) and
  log1p-compressed, plus step features (weekday, expected-closed flag).
* A dense head combines the last hidden state, the known calendar of the
  ``horizon`` target days and ``log s`` and outputs all horizons at once (MIMO).
* Output = softplus -> mean demand on the scaled level. Loss = Tweedie deviance
  (power 1.3), the same objective as the gradient-boosting models; days on
  which the shop is expected to be closed are excluded from the loss (their
  forecast is set to zero by the operating calendar anyway).
* Early stopping on the last ``horizon`` days of the training history (an
  internal validation window; the test window is never touched). Afterwards
  the network is re-trained from scratch on *all* windows, including the most
  recent ones, for the best number of epochs (``refit=True``).
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd

from src.data.calendar import OperatingCalendar, calendar_features
from src.data.panel import PanelData
from src.models.base import Forecaster
from src.utils.logging import get_logger

log = get_logger(__name__)

N_STEP_FEAT = 3   # sin(dow), cos(dow), closed
N_FUT_FEAT = 9    # one-hot dow (7), bank holiday, closed


def _step_features(dates, cal: OperatingCalendar) -> np.ndarray:
    c = calendar_features(dates, cal.is_closed(dates))
    ang = 2 * np.pi * c["dow"].to_numpy() / 7
    return np.stack([np.sin(ang), np.cos(ang), c["is_closed"].to_numpy(np.float32)], axis=1).astype(np.float32)


def _future_features(dates, cal: OperatingCalendar) -> np.ndarray:
    c = calendar_features(dates, cal.is_closed(dates))
    onehot = np.eye(7, dtype=np.float32)[c["dow"].to_numpy()]
    return np.concatenate([onehot, c[["is_holiday", "is_closed"]].to_numpy(np.float32)], axis=1)  # (H, 9)


class LSTMForecaster(Forecaster):
    name = "lstm"
    is_global = True

    def __init__(self, horizon: int = 28, input_window: int = 56, hidden_size: int = 64, num_layers: int = 1,
                 dropout: float = 0.0, epochs: int = 20, batch_size: int = 512, learning_rate: float = 1e-3,
                 patience: int = 3, tweedie_power: float = 1.3, refit: bool = True, seed: int = 42,
                 calendar_aware: bool = True, **_ignored) -> None:
        super().__init__(calendar_aware=calendar_aware, horizon=horizon, input_window=input_window,
                         hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, epochs=epochs,
                         batch_size=batch_size, learning_rate=learning_rate, patience=patience,
                         tweedie_power=tweedie_power, refit=refit)
        self.horizon, self.L = horizon, input_window
        self.hidden_size, self.num_layers, self.dropout = hidden_size, num_layers, dropout
        self.epochs, self.batch_size, self.lr, self.patience, self.seed = epochs, batch_size, learning_rate, patience, seed
        self.p, self.refit = tweedie_power, refit
        self.state_dict = None
        self.best_epoch = 0
        self.history: list[dict] = []

    # -- network -------------------------------------------------------------
    def _build(self):
        import torch
        import torch.nn as nn

        H, hs = self.horizon, self.hidden_size

        class Net(nn.Module):
            def __init__(self, layers: int, drop: float):
                super().__init__()
                self.lstm = nn.LSTM(1 + N_STEP_FEAT, hs, num_layers=layers, batch_first=True,
                                    dropout=drop if layers > 1 else 0.0)
                self.head = nn.Sequential(nn.Linear(hs + H * N_FUT_FEAT + 1, 128), nn.ReLU(), nn.Linear(128, H))

            def forward(self, x, fut, log_scale):
                _, (h, _) = self.lstm(x)
                z = torch.cat([h[-1], fut.flatten(1), log_scale], dim=1)
                return nn.functional.softplus(self.head(z)) + 1e-6

        return Net(self.num_layers, self.dropout)

    def _loss(self, mu, y, mask):
        p = self.p
        ll = -y * mu.pow(1 - p) / (1 - p) + mu.pow(2 - p) / (2 - p)
        return (ll * mask).sum() / mask.sum().clamp(min=1.0)

    # -- data ----------------------------------------------------------------
    def _windows(self, hist: PanelData, origins: list[int], with_target: bool, cal: OperatingCalendar):
        Y = hist.Y
        n = Y.shape[0]
        step_f = _step_features(hist.dates, cal)
        X, F, S, T, M = [], [], [], [], []
        for o in origins:
            w = Y[:, o - self.L + 1: o + 1]
            s = 1.0 + w.mean(axis=1, keepdims=True)
            x = np.concatenate([np.log1p(w / s)[..., None],
                                np.broadcast_to(step_f[o - self.L + 1: o + 1], (n, self.L, N_STEP_FEAT))], axis=2)
            if with_target:
                n_avail = min(self.horizon, Y.shape[1] - 1 - o)
                tdates = hist.dates[o + 1: o + 1 + n_avail]
                if n_avail < self.horizon:  # windows at the end of the history: extend dates, mask targets
                    tdates = tdates.append(pd.date_range(tdates[-1] + pd.DateOffset(days=1), periods=self.horizon - n_avail))
                tgt = np.zeros((n, self.horizon), np.float32)
                tgt[:, :n_avail] = Y[:, o + 1: o + 1 + n_avail] / s
                open_t = (~cal.is_closed(tdates)).astype(np.float32)
                mask = np.zeros_like(tgt)
                mask[:, :n_avail] = open_t[:n_avail]
                T.append(tgt); M.append(mask)
            else:
                tdates = hist.future_dates(self.horizon)
            F.append(np.broadcast_to(_future_features(tdates, cal), (n, self.horizon, N_FUT_FEAT)))
            X.append(x); S.append(s)
        out = [np.concatenate(X).astype(np.float32), np.concatenate(F).astype(np.float32), np.concatenate(S).astype(np.float32)]
        if with_target:
            out += [np.concatenate(T), np.concatenate(M)]
        return out

    def _train(self, tensors, n_epochs: int, val=None):
        """Train a fresh network; with ``val`` use early stopping and return the best state."""
        import torch

        torch.manual_seed(self.seed)
        Xtr, Ftr, Ltr, Ytr, Mtr = tensors
        net = self._build()
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, best_ep, bad, hist = np.inf, None, 0, 0, []
        for ep in range(n_epochs):
            t0 = time.time(); net.train()
            perm = torch.randperm(len(Xtr), generator=g)
            tot = 0.0
            for i in range(0, len(perm), self.batch_size):
                b = perm[i: i + self.batch_size]
                loss = self._loss(net(Xtr[b], Ftr[b], Ltr[b]), Ytr[b], Mtr[b])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); tot += loss.item() * len(b)
            rec = {"epoch": ep + 1, "train_tweedie": tot / len(perm), "sec": time.time() - t0}
            if val is not None:
                Xva, Fva, Lva, Yva, Mva = val
                net.eval()
                with torch.no_grad():
                    mu = net(Xva, Fva, Lva)
                    s = torch.exp(Lva)
                    rec["val_tweedie"] = float(self._loss(mu, Yva, Mva))
                    rec["val_rmse"] = float(torch.sqrt((((mu - Yva) * s) ** 2 * Mva).sum() / Mva.sum()))
                if rec["val_rmse"] < best - 1e-4:
                    best, best_state, best_ep, bad = rec["val_rmse"], copy.deepcopy(net.state_dict()), ep + 1, 0
                else:
                    bad += 1
            hist.append(rec)
            log.info("LSTM %s epoch %d %s", "fit" if val is not None else "refit", ep + 1,
                     {k: round(v, 4) for k, v in rec.items() if k != "epoch"})
            if val is not None and bad >= self.patience:
                break
        return (best_state if val is not None else copy.deepcopy(net.state_dict())), best_ep, hist

    # -- API -----------------------------------------------------------------
    def fit(self, hist: PanelData) -> "LSTMForecaster":
        import torch

        np.random.seed(self.seed)
        torch.set_num_threads(8)
        cal = hist.operating_calendar()
        T = hist.n_days
        val_origin = T - 1 - self.horizon
        tt = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731

        def pack(origins):
            X, F, S, Yt, M = self._windows(hist, origins, True, cal)
            return tt(X), tt(F), tt(np.log(S)), tt(Yt), tt(M)

        train_origins = list(range(self.L - 1, val_origin - self.horizon + 1))  # targets end before validation window
        state, best_ep, h1 = self._train(pack(train_origins), self.epochs, val=pack([val_origin]))
        self.best_epoch = max(best_ep, 1)
        self.history = [{**r, "phase": "early_stopping"} for r in h1]
        if self.refit:
            all_origins = list(range(self.L - 1, T - 1))  # every window with at least one target day
            state, _, h2 = self._train(pack(all_origins), self.best_epoch)
            self.history += [{**r, "phase": "refit"} for r in h2]
        self.state_dict = state
        return self

    def _predict(self, hist: PanelData, horizon: int) -> np.ndarray:
        import torch

        if self.state_dict is None:
            raise RuntimeError("lstm is not fitted")
        if hist.n_days < self.L:
            raise ValueError(f"lstm needs at least {self.L} days of history")
        if horizon > self.horizon:
            raise ValueError(f"lstm trained for horizon <= {self.horizon}")
        net = self._build(); net.load_state_dict(self.state_dict); net.eval()
        X, F, S = self._windows(hist, [hist.n_days - 1], False, hist.operating_calendar())
        with torch.no_grad():
            p = net(torch.from_numpy(X), torch.from_numpy(F), torch.from_numpy(np.log(S))).numpy()
        return (p * S)[:, :horizon]
