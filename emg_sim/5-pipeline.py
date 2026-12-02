"""Signal conditioning, windowing and feature extraction for surface EMG."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, sosfilt, iirnotch, filtfilt, lfilter

BANDS = ((20.0, 60.0), (60.0, 120.0), (120.0, 250.0), (250.0, 450.0))
FEATURE_NAMES = ("mav", "rms", "wl", "zc", "ssc", "skew", "kurt",
                 "bp20_60", "bp60_120", "bp120_250", "bp250_450",
                 "centroid", "logrms")


def bandpass_sos(fs=2000.0, lo=20.0, hi=450.0, order=4):
    return butter(order, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="band", output="sos")


def notch_coeffs(fs=2000.0, f0=50.0, q=30.0):
    return iirnotch(f0 / (fs / 2.0), q)


def condition(x, fs=2000.0, zero_phase=True):
    """Band-pass 20-450 Hz plus a 50 Hz notch. zero_phase=False for real-time use."""
    x = np.asarray(x, dtype=float)
    sos = bandpass_sos(fs)
    b, a = notch_coeffs(fs)
    if zero_phase:
        y = sosfiltfilt(sos, x, axis=0)
        y = filtfilt(b, a, y, axis=0)
    else:
        y = sosfilt(sos, x, axis=0)
        y = lfilter(b, a, y, axis=0)
    return y


def windows(x, fs=2000.0, win_ms=200.0, hop_ms=50.0):
    w = int(fs * win_ms / 1000.0)
    h = int(fs * hop_ms / 1000.0)
    if x.shape[0] < w:
        return np.empty((0, w, x.shape[1])), np.empty(0, dtype=int)
    starts = np.arange(0, x.shape[0] - w + 1, h)
    W = np.stack([x[s:s + w] for s in starts])
    return W, starts


def window_labels(labels, starts, win, fs=2000.0):
    """A window is a word window when at least half of it is inside the word."""
    out = []
    for s in starts:
        seg = labels[s:s + win]
        words = seg[seg != "rest"]
        out.append(words[0] if len(words) * 2 >= len(seg) else "rest")
    return np.array(out, dtype=object)


def _features_one(seg, fs):
    """seg: (win, channels) -> (13, channels)."""
    n, ch = seg.shape
    mav = np.mean(np.abs(seg), axis=0)
    rms = np.sqrt(np.mean(seg ** 2, axis=0))
    wl = np.sum(np.abs(np.diff(seg, axis=0)), axis=0)
    d1 = np.diff(seg, axis=0)
    zc = np.sum(np.diff(np.signbit(seg).astype(np.int8), axis=0) != 0, axis=0) / n
    ssc = np.sum(np.diff(np.signbit(d1).astype(np.int8), axis=0) != 0, axis=0) / n
    mu = seg.mean(axis=0)
    sd = seg.std(axis=0) + 1e-9
    skew = np.mean(((seg - mu) / sd) ** 3, axis=0)
    kurt = np.mean(((seg - mu) / sd) ** 4, axis=0) - 3.0
    win = np.hanning(n)[:, None]
    spec = np.abs(np.fft.rfft(seg * win, axis=0)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    total = spec.sum(axis=0) + 1e-12
    bands = []
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        bands.append(spec[m].sum(axis=0) / total)
    centroid = (spec * freqs[:, None]).sum(axis=0) / total
    feats = [mav, rms, wl, zc, ssc, skew, kurt, *bands, centroid, np.log(rms + 1e-9)]
    return np.stack(feats)


def features(W, fs=2000.0):
    """W: (n_windows, win, channels) -> (n_windows, 13*channels)."""
    if W.shape[0] == 0:
        return np.empty((0, len(FEATURE_NAMES) * W.shape[2]))
    out = np.stack([_features_one(w, fs).reshape(-1) for w in W])
    return out
