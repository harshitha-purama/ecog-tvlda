"""Causal helpers for continuous decoding."""
import numpy as np


def lagged(F, lags):
    """(C, T) -> (T, C * lags). Row t holds features from t - lags + 1 to t."""
    C, T = F.shape
    out = np.zeros((T, C * lags))
    for l in range(lags):
        out[l:, l * C:(l + 1) * C] = F[:, :T - l].T
    return out


def smooth_pred(p, k=5):
    """Causal moving average of the decoder output (250 ms at 20 Hz)."""
    out = np.copy(p)
    for t in range(len(p)):
        out[t] = p[max(0, t - k + 1):t + 1].mean(0)
    return out
