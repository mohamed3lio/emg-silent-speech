"""Synthetic surface-EMG generator for a small Egyptian-Arabic silent-speech vocabulary.

Model: each electrode channel is driven by a population of motor units whose firing
rate follows a muscle-activation envelope. The MUAP trains are summed, then corrupted
with broadband noise at a chosen SNR, 50 Hz mains interference and slow baseline drift.

This is a SIMULATION. It validates the signal-processing and classification pipeline,
it does not predict real-world accuracy on a real face/neck recording.
"""
from __future__ import annotations

import numpy as np

FS = 2000
CHANNELS = ("jaw", "lip", "cheek", "neck")

# Each word: duration (s) plus per-channel activation envelopes, given as
# (start, end, level) segments in normalised time 0..1.
VOCAB = [
    dict(key="hammam", ar="حمام", en="bathroom", dur=0.95, env={
        "jaw":   [(0.00, 0.06, 0.06), (0.06, 0.18, 0.35), (0.18, 0.34, 0.25),
                  (0.34, 0.48, 0.80), (0.48, 0.62, 0.20), (0.62, 0.78, 0.70),
                  (0.78, 1.00, 0.10)],
        "lip":   [(0.00, 0.05, 0.05), (0.05, 0.16, 0.90), (0.16, 0.30, 0.15),
                  (0.30, 0.55, 0.20), (0.55, 0.72, 0.85), (0.72, 1.00, 0.12)],
        "cheek": [(0.00, 0.50, 0.08), (0.50, 0.80, 0.22), (0.80, 1.00, 0.08)],
        "neck":  [(0.00, 0.06, 0.05), (0.06, 0.22, 0.95), (0.22, 0.45, 0.30),
                  (0.45, 0.75, 0.60), (0.75, 1.00, 0.12)],
    }),
    dict(key="anam", ar="أنام", en="sleep", dur=0.85, env={
        "jaw":   [(0.00, 0.10, 0.08), (0.10, 0.30, 0.55), (0.30, 0.50, 0.15),
                  (0.50, 0.70, 0.50), (0.70, 1.00, 0.10)],
        "lip":   [(0.00, 0.20, 0.10), (0.20, 0.45, 0.18), (0.45, 1.00, 0.10)],
        "cheek": [(0.00, 0.85, 0.08)],
        "neck":  [(0.00, 0.08, 0.05), (0.08, 0.35, 0.85), (0.35, 0.60, 0.35),
                  (0.60, 0.85, 0.75), (0.85, 1.00, 0.12)],
    }),
    dict(key="akl", ar="أكل", en="food", dur=0.65, env={
        "jaw":   [(0.00, 0.08, 0.06), (0.08, 0.22, 0.95), (0.22, 0.38, 0.25),
                  (0.38, 0.55, 0.90), (0.55, 1.00, 0.10)],
        "lip":   [(0.00, 0.65, 0.10)],
        "cheek": [(0.00, 0.65, 0.08)],
        "neck":  [(0.00, 0.10, 0.05), (0.10, 0.35, 0.40), (0.35, 0.60, 0.25),
                  (0.60, 1.00, 0.08)],
    }),
    dict(key="ashrab", ar="أشرب", en="drink", dur=0.90, env={
        "jaw":   [(0.00, 0.08, 0.06), (0.08, 0.24, 0.60), (0.24, 0.40, 0.22),
                  (0.40, 0.58, 0.55), (0.58, 0.78, 0.20), (0.78, 1.00, 0.08)],
        "lip":   [(0.00, 0.10, 0.10), (0.10, 0.32, 0.70), (0.32, 0.52, 0.30),
                  (0.52, 0.80, 0.65), (0.80, 1.00, 0.10)],
        "cheek": [(0.00, 0.90, 0.10)],
        "neck":  [(0.00, 0.08, 0.05), (0.08, 0.45, 0.65), (0.45, 0.70, 0.45),
                  (0.70, 1.00, 0.12)],
    }),
    dict(key="dawa", ar="دواء", en="medicine", dur=0.85, env={
        "jaw":   [(0.00, 0.06, 0.05), (0.06, 0.22, 0.90), (0.22, 0.36, 0.20),
                  (0.36, 0.55, 0.70), (0.55, 1.00, 0.10)],
        "lip":   [(0.00, 0.12, 0.10), (0.12, 0.40, 0.25), (0.40, 0.62, 0.60),
                  (0.62, 0.85, 0.30), (0.85, 1.00, 0.10)],
        "cheek": [(0.00, 0.85, 0.10)],
        "neck":  [(0.00, 0.08, 0.05), (0.08, 0.40, 0.35), (0.40, 0.65, 0.25),
                  (0.65, 1.00, 0.10)],
    }),
    dict(key="taaban", ar="تعبان", en="tired", dur=0.95, env={
        "jaw":   [(0.00, 0.08, 0.06), (0.08, 0.25, 0.65), (0.25, 0.42, 0.20),
                  (0.42, 0.60, 0.60), (0.60, 0.78, 0.18), (0.78, 1.00, 0.08)],
        "lip":   [(0.00, 0.15, 0.10), (0.15, 0.55, 0.35), (0.55, 1.00, 0.12)],
        "cheek": [(0.00, 0.10, 0.08), (0.10, 0.50, 0.55), (0.50, 0.75, 0.20),
                  (0.75, 1.00, 0.08)],
        "neck":  [(0.00, 0.08, 0.05), (0.08, 0.45, 0.70), (0.45, 0.80, 0.55),
                  (0.80, 1.00, 0.12)],
    }),
]

VOCAB_BY_KEY = {w["key"]: w for w in VOCAB}


def _envelope(segments, n):
    x = np.zeros(n)
    for s, e, lvl in segments:
        i0 = int(s * n)
        i1 = max(int(e * n), i0 + 1)
        x[i0:i1] = np.maximum(x[i0:i1], lvl)
    w = max(3, n // 40)
    k = np.hanning(w)
    k /= k.sum()
    return np.convolve(x, k, mode="same")


def _muap(fs, width_ms, amp, rng):
    n = max(8, int(fs * width_ms / 1000.0))
    t = np.arange(n) / fs
    t0 = t[-1] / 2.0
    sig = 0.30 * width_ms / 1000.0
    return amp * ((t - t0) / sig) * np.exp(-((t - t0) ** 2) / (2 * sig ** 2))


def _spike_train(env, fs, rng, rmin=8.0, rmax=45.0):
    n = env.size
    rate = rmin + (rmax - rmin) * env
    cum = np.cumsum(rate) / fs
    total = cum[-1]
    if total <= 0:
        return np.zeros(n)
    count = int(rng.poisson(total))
    if count == 0:
        return np.zeros(n)
    ev = np.sort(rng.random(count)) * total
    idx = np.clip(np.searchsorted(cum, ev), 0, n - 1)
    train = np.zeros(n)
    np.add.at(train, idx, 1.0)
    return train


def _channel_signal(env, fs, rng, n_mu=24):
    """Sum of n_mu motor-unit trains. Amplitude grows with firing rate, which is how
    real surface EMG tracks muscle activation (RMS ~ sqrt(rate))."""
    n = env.size
    out = np.zeros(n)
    for _ in range(n_mu):
        width = rng.uniform(9.0, 20.0)
        amp = float(rng.uniform(0.6, 1.4)) / np.sqrt(n_mu)
        train = _spike_train(env, fs, rng, rmin=6.0, rmax=60.0)
        out += np.convolve(train, _muap(fs, width, amp, rng), mode="same")
    return out


def make_trial(word, fs=FS, snr_db=15.0, rng=None, channels=CHANNELS,
               pre=0.6, post=0.7, line_noise=True, drift=True):
    rng = np.random.default_rng(rng)
    n_pre = int(pre * fs)
    n_word = int(word["dur"] * fs)
    n_post = int(post * fs)
    n = n_pre + n_word + n_post
    sig = np.zeros((n, len(channels)))
    for j, ch in enumerate(channels):
        env = np.zeros(n)
        env[n_pre:n_pre + n_word] = _envelope(word["env"][ch], n_word)
        sig[:, j] = _channel_signal(env, fs, rng)
    active = slice(n_pre, n_pre + n_word)
    # one shared gain for all channels (real electrodes have fixed gains), so the
    # relative level between channels carries information instead of being erased
    g = float(np.max([np.sqrt(np.mean(sig[active, j] ** 2)) for j in range(len(channels))])) + 1e-12
    sig /= g
    sig += rng.normal(0.0, 10 ** (-snr_db / 20.0), sig.shape)
    t = np.arange(n) / fs
    if line_noise:
        for f, a in ((50.0, 0.05), (100.0, 0.03), (150.0, 0.015)):
            sig += (a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)))[:, None]
    if drift:
        sig += (0.25 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 2 * np.pi)))[:, None]
    label = np.full(n, "rest", dtype=object)
    label[active] = word["key"]
    return dict(signal=sig, label=label, span=(n_pre, n_pre + n_word),
                fs=fs, channels=list(channels), word=word["key"])


def make_dataset(n_trials=25, snr_db=15.0, channels=CHANNELS, seed=0):
    rng = np.random.default_rng(seed)
    trials = []
    for w in VOCAB:
        for _ in range(n_trials):
            trials.append(make_trial(w, snr_db=snr_db, channels=channels,
                                     rng=int(rng.integers(1 << 31))))
    rng.shuffle(trials)
    return trials


def make_stream(sequence=None, n_words=12, snr_db=15.0, channels=CHANNELS, seed=7,
                gap=0.7):
    """Concatenate word trials into one continuous recording, with rest gaps."""
    rng = np.random.default_rng(seed)
    if sequence is None:
        keys = [w["key"] for w in VOCAB]
        sequence = [keys[int(i)] for i in rng.integers(0, len(keys), n_words)]
    parts, spans, cursor = [], [], 0
    for key in sequence:
        tr = make_trial(VOCAB_BY_KEY[key], snr_db=snr_db, channels=channels,
                        rng=int(rng.integers(1 << 31)))
        parts.append(tr["signal"])
        spans.append((cursor + tr["span"][0], cursor + tr["span"][1], key))
        cursor += tr["signal"].shape[0]
        parts.append(np.zeros((int(gap * tr["fs"]), tr["signal"].shape[1])))
        cursor += int(gap * tr["fs"])
    return np.vstack(parts), spans, sequence
