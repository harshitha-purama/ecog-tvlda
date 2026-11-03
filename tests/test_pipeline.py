import numpy as np
import pytest

from ecog_decoder.continuous import lagged, smooth_pred
from ecog_decoder.pipeline import (BIN, FS, TVLDAMulti, cue_onsets, cv_accuracy, decimated_subset,
                                   epoch, grid_position, highgamma_logpower)


def test_grid_layout_covers_every_position_once():
    assert len({grid_position(ch) for ch in range(60)}) == 60


@pytest.mark.parametrize("row,col", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_decimation_gives_15_electrodes(row, col):
    assert len(decimated_subset(row, col)) == 15


def test_cue_onsets_finds_gesture_starts_only():
    idx, lab = cue_onsets(np.array([0, 0, 1, 1, 0, 3, 3, 0, 2]))
    assert idx.tolist() == [2, 5, 8] and lab.tolist() == [1, 3, 2]


def test_highgamma_is_causal():
    """Future data must not noticeably change earlier bins. Whitening subtracts the
    whole-recording mean, so the effect is tiny rather than exactly zero."""
    x = np.random.default_rng(0).normal(size=(4, FS * 70))
    cut = FS * 65
    changed = x.copy()
    changed[0, cut:] += np.random.default_rng(9).normal(0, 20, x.shape[1] - cut)
    a, b = highgamma_logpower(x), highgamma_logpower(changed)
    done = cut // BIN
    assert np.abs(a[:, :done] - b[:, :done]).max() < 1e-3
    assert np.abs(a[:, done + 1:] - b[:, done + 1:]).max() > 1


def test_highgamma_detects_band_power():
    rng = np.random.default_rng(1)
    t = np.arange(FS * 70) / FS
    x = rng.normal(size=(4, t.size))
    burst = (t > 65) & (t < 67)
    x[0, burst] += 20 * np.sin(2 * np.pi * 120 * t[burst])
    f = highgamma_logpower(x, whitening=False)
    f0 = f[0] - f[1]
    assert f0[int(66 * FS / BIN)] > f0[int(62 * FS / BIN)] + 1


def test_lagged_uses_only_the_past():
    F = np.arange(1, 13, dtype=float).reshape(2, 6)
    out = lagged(F, 3)
    assert out[0].tolist() == [1, 7, 0, 0, 0, 0]
    assert out[5].tolist() == [6, 12, 5, 11, 4, 10]


def test_smooth_pred_is_causal():
    p = np.zeros((10, 1))
    p[7] = 5
    assert np.all(smooth_pred(p, 3)[:7] == 0)


def test_epoch_shape():
    feat = np.zeros((6, 400))
    trials = epoch(feat, np.array([FS * 5, FS * 10]), 0.0)
    assert trials.shape == (2, 30, 6)


def _trials(separation, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([1, 2, 3], 15)
    X = rng.normal(size=(45, 20, 8))
    for i, c in enumerate(y):
        X[i, 5:15, c] += separation
    return X, y


def test_tvlda_learns_separable_classes():
    X, y = _trials(3.0)
    assert (TVLDAMulti(n_comp=2).fit(X[::2], y[::2]).predict(X[1::2]) == y[1::2]).mean() > 0.9


def test_tvlda_is_near_chance_without_signal():
    """Guards against leakage in the cross-validation."""
    X, y = _trials(0.0)
    assert cv_accuracy(X, y, n_comp=1, reps=2, folds=5).mean() < 0.55
