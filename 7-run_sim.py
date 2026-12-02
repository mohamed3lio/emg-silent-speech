#!/usr/bin/env python3
"""End-to-end simulation of the surface-EMG silent-speech pipeline.

    python3 run_sim.py            # full run: dataset, cross-validation, figures, stream demo
    python3 run_sim.py --quick    # smaller dataset, faster

Outputs: figures/*.png, results.json, and a console "live detection" trace.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from emg_sim import pipeline as P
from emg_sim.classifier import LDA, KNN, Standardizer, confusion, grouped_folds
from emg_sim.synthetic import (VOCAB, VOCAB_BY_KEY, CHANNELS, FS, make_dataset,
                               make_stream)

FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
LABELS = [w["key"] for w in VOCAB] + ["rest"]
AR = {w["key"]: w["ar"] for w in VOCAB}
AR["rest"] = "سكوت"

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})


def build_xy(trials, win_ms=200.0, hop_ms=50.0):
    X, y, g = [], [], []
    for i, tr in enumerate(trials):
        cond = P.condition(tr["signal"], tr["fs"])
        W, starts = P.windows(cond, tr["fs"], win_ms, hop_ms)
        F = P.features(W, tr["fs"])
        lab = P.window_labels(tr["label"], starts, W.shape[1], tr["fs"])
        X.append(F)
        y.append(lab)
        g.append(np.full(len(lab), i))
    return np.vstack(X), np.concatenate(y), np.concatenate(g)


def cv_eval(X, y, g, k=5, seed=0):
    """Window accuracy, window predictions, and whole-word accuracy.

    Whole-word accuracy is the number that matters for the device: sum the LDA
    decisions over every window inside one spoken word, then take the argmax.
    """
    preds = np.empty(len(y), dtype=object)
    accs = []
    word_true, word_pred = {}, {}
    for tr_idx, te_idx in grouped_folds(g, k, seed):
        sc = Standardizer().fit(X[tr_idx])
        clf = LDA().fit(sc.transform(X[tr_idx]), y[tr_idx])
        Xte = sc.transform(X[te_idx])
        p = clf.predict(Xte)
        preds[te_idx] = p
        accs.append(float(np.mean(p == y[te_idx])))
        D = clf.decision(Xte)
        yte, gte = y[te_idx], g[te_idx]
        for gid in np.unique(gte):
            m = gte == gid
            words = yte[m][yte[m] != "rest"]
            if len(words) == 0:
                continue
            word_true[gid] = max(set(words), key=list(words).count)
            idx = np.where(m & (yte != "rest"))[0]
            score = D[idx].sum(axis=0)
            word_pred[gid] = clf.classes_[int(np.argmax(score))]
    gids = sorted(word_true)
    word_acc = float(np.mean([word_pred[g] == word_true[g] for g in gids]))
    return float(np.mean(accs)), preds, word_acc


def plot_raw(trials):
    tr = next(t for t in trials if t["word"] == "ashrab")
    t = np.arange(tr["signal"].shape[0]) / tr["fs"]
    s0, s1 = tr["span"]
    fig, axes = plt.subplots(len(tr["channels"]), 1, figsize=(8, 6), sharex=True)
    for j, ch in enumerate(tr["channels"]):
        axes[j].plot(t, tr["signal"][:, j], lw=0.5, color="#2b6cb0")
        axes[j].axvspan(t[s0], t[s1], color="#f6ad55", alpha=0.18, lw=0)
        axes[j].set_ylabel(ch)
    axes[0].set_title('Raw synthetic surface EMG - word "ashrab" (drink), 15 dB SNR')
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "01_raw_signal.png"))
    plt.close(fig)


def plot_conditioned(trials):
    tr = next(t for t in trials if t["word"] == "ashrab")
    raw = tr["signal"]
    cond = P.condition(raw, tr["fs"])
    t = np.arange(raw.shape[0]) / tr["fs"]
    s0, s1 = tr["span"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    axes[0].plot(t, raw[:, 0], lw=0.5, color="#a0aec0")
    axes[0].set_ylabel("raw (jaw)")
    axes[1].plot(t, cond[:, 0], lw=0.5, color="#2f855a")
    axes[1].axvspan(t[s0], t[s1], color="#f6ad55", alpha=0.18, lw=0)
    axes[1].set_ylabel("20-450 Hz + notch")
    axes[1].set_xlabel("time (s)")
    axes[0].set_title("Conditioning: band-pass, 50 Hz notch, baseline drift removed")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "02_conditioning.png"))
    plt.close(fig)


def plot_features(X, y):
    means = np.stack([X[y == w].mean(axis=0) for w in LABELS])
    sd = X.std(axis=0) + 1e-9
    Z = (means - X.mean(axis=0)) / sd
    nf = Z.shape[1] // len(CHANNELS)
    fig, axes = plt.subplots(1, len(CHANNELS), figsize=(11, 3.4))
    for j, ch in enumerate(CHANNELS):
        block = Z[:, j * nf:(j + 1) * nf]
        im = axes[j].imshow(block, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
        axes[j].set_yticks(range(len(LABELS)))
        axes[j].set_yticklabels([f'{l} ({AR[l]})' for l in LABELS])
        axes[j].set_xticks(range(nf))
        axes[j].set_xticklabels(P.FEATURE_NAMES, rotation=90, fontsize=6)
        axes[j].set_title(ch)
        axes[j].grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="z-score")
    fig.suptitle("Mean feature vector per word (13 features x 4 channels)", y=1.02)
    fig.savefig(os.path.join(FIG, "03_features.png"), bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y, preds, acc):
    labels, M = confusion(y, preds, LABELS)
    Mn = M / np.maximum(M.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f'{l}\n{AR[l]}' for l in labels], fontsize=7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([f'{l} ({AR[l]})' for l in labels], fontsize=7)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if M[i, j]:
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if Mn[i, j] > 0.55 else "#1a202c")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Window-level confusion, held-out trials - accuracy {acc*100:.1f}%")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="row fraction")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "04_confusion.png"))
    plt.close(fig)


def snr_sweep(n_trials=10, snrs=(0, 5, 10, 15, 20)):
    out = []
    for snr in snrs:
        trials = make_dataset(n_trials=n_trials, snr_db=snr, seed=100 + snr)
        X, y, g = build_xy(trials)
        acc, _, wacc = cv_eval(X, y, g, k=4, seed=1)
        out.append({"snr_db": snr, "accuracy": round(acc, 4),
                    "word_accuracy": round(wacc, 4), "windows": int(len(y))})
        print(f"  SNR {snr:2d} dB -> accuracy {acc*100:5.1f}%  ({len(y)} windows)")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot([o["snr_db"] for o in out], [o["accuracy"] * 100 for o in out],
            "o-", color="#2b6cb0", lw=2)
    ax.set_xlabel("signal-to-noise ratio (dB)")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy vs electrode SNR (5-fold, held-out trials)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "05_snr_sweep.png"))
    plt.close(fig)
    return out


def channel_ablation(n_trials=12):
    configs = [("jaw",), ("jaw", "lip"), ("jaw", "lip", "neck"), CHANNELS]
    out = []
    for cfg in configs:
        trials = make_dataset(n_trials=n_trials, snr_db=15, channels=cfg, seed=55)
        X, y, g = build_xy(trials)
        acc, _, wacc = cv_eval(X, y, g, k=4, seed=2)
        name = "+".join(cfg)
        out.append({"channels": list(cfg), "accuracy": round(acc, 4),
                    "word_accuracy": round(wacc, 4), "n_channels": len(cfg)})
        print(f"  channels {name:26s} -> accuracy {acc*100:5.1f}%")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar([o["n_channels"] for o in out], [o["accuracy"] * 100 for o in out],
           color="#2f855a", width=0.55)
    for o in out:
        ax.text(o["n_channels"], o["accuracy"] * 100 + 1.5,
                "+".join(o["channels"]), ha="center", fontsize=7)
    ax.set_xlabel("number of EMG channels")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_title("How many channels do you actually need?")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "06_channel_ablation.png"))
    plt.close(fig)
    return out


def stream_demo(clf, sc, snr_db=15.0, n_words=12, seed=11):
    """Run the detector on one continuous recording, like the real device would."""
    sig, spans, seq = make_stream(n_words=n_words, snr_db=snr_db, seed=seed)
    cond = P.condition(sig, FS, zero_phase=False)      # causal, real-time friendly
    W, starts = P.windows(cond, FS, 200.0, 50.0)
    F = sc.transform(P.features(W, FS))
    proba = clf.predict_proba(F)
    energy = np.mean(np.abs(W), axis=(1, 2))
    gate = max(0.08, 0.35 * float(np.median(energy)))
    k = 3
    sm = np.stack([proba[max(0, i - k + 1):i + 1].mean(axis=0) for i in range(len(proba))])
    pred = clf.classes_[np.argmax(sm, axis=1)]
    conf = sm.max(axis=1)
    # onset detection: one event per activation burst (rising edge), not per window
    events, prev_active = [], False
    for i, p in enumerate(pred):
        active = energy[i] > gate and conf[i] > 0.45 and p != "rest"
        if active and not prev_active:
            events.append({"t": round(float(starts[i] / FS + 0.1), 2), "word": str(p),
                           "ar": AR[str(p)], "conf": round(float(conf[i]), 3)})
        prev_active = active
    hit, false_pos, used = 0, 0, set()
    for ev in events:
        t = ev["t"]
        match = None
        for idx, (a, b, key) in enumerate(spans):
            if a / FS - 0.35 <= t <= b / FS + 0.35 and key == ev["word"]:
                match = idx
                break
        if match is not None and match not in used:
            used.add(match)
            hit += 1
        else:
            false_pos += 1
    return {
        "sequence": list(seq),
        "events": events,
        "words_sent": len(spans),
        "words_detected_correct": hit,
        "missed": len(spans) - len(used),
        "false_positives": false_pos,
        "word_level_recall": round(hit / max(1, len(spans)), 3),
        "word_level_precision": round(hit / max(1, hit + false_pos), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_trials = 8 if args.quick else 20
    k = 3 if args.quick else 5

    print("1/5  generating synthetic dataset ...")
    trials = make_dataset(n_trials=n_trials, snr_db=15.0, seed=0)
    print(f"     {len(trials)} trials, {len(VOCAB)} words, {len(CHANNELS)} channels, {FS} Hz")

    print("2/5  conditioning, windowing, features ...")
    X, y, g = build_xy(trials)
    print(f"     {X.shape[0]} windows x {X.shape[1]} features")

    print("3/5  training + cross-validated evaluation ...")
    acc, preds, word_acc = cv_eval(X, y, g, k=k, seed=0)
    labels, M = confusion(y, preds, LABELS)
    per_word = {l: round(float(np.mean(preds[y == l] == l)), 3) for l in labels}
    print(f"     held-out window accuracy {acc*100:.1f}%   whole-word accuracy {word_acc*100:.1f}%")

    sc = Standardizer().fit(X)
    clf = LDA().fit(sc.transform(X), y)
    knn_acc = None
    if not args.quick:
        preds_knn = np.empty(len(y), dtype=object)
        for tr_idx, te_idx in grouped_folds(g, 5, 0):
            s2 = Standardizer().fit(X[tr_idx])
            p2 = KNN(k=7).fit(s2.transform(X[tr_idx]), y[tr_idx]).predict(s2.transform(X[te_idx]))
            preds_knn[te_idx] = p2
        knn_acc = round(float(np.mean(preds_knn == y)), 4)
        print(f"     kNN(k=7) baseline {knn_acc*100:.1f}%")

    print("4/5  figures ...")
    plot_raw(trials)
    plot_conditioned(trials)
    plot_features(X, y)
    plot_confusion(y, preds, acc)
    snr = snr_sweep(n_trials=6 if args.quick else 10)
    chan = channel_ablation(n_trials=6 if args.quick else 12)

    print("5/5  live streaming demo (causal filter, 3-window smoothing) ...")
    stream = stream_demo(clf, sc, n_words=8 if args.quick else 12)
    for ev in stream["events"]:
        print(f"     t={ev['t']:5.2f}s  {ev['word']:10s} {ev['ar']:8s} conf {ev['conf']:.2f}")
    print(f"     word-level recall {stream['word_level_recall']*100:.0f}% "
          f"precision {stream['word_level_precision']*100:.0f}%")

    results = {
        "generated_at": "2026-12-02",
        "fs_hz": FS,
        "channels": list(CHANNELS),
        "vocab": [{"key": w["key"], "ar": w["ar"], "en": w["en"]} for w in VOCAB],
        "n_trials": len(trials),
        "n_windows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "window_ms": 200,
        "hop_ms": 50,
        "accuracy_window_lda": round(acc, 4),
        "accuracy_word_lda": round(word_acc, 4),
        "accuracy_window_knn": knn_acc,
        "per_word_recall": per_word,
        "confusion": {"labels": labels, "matrix": M.tolist()},
        "snr_sweep": snr,
        "channel_ablation": chan,
        "stream": stream,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("done ->", os.path.join(HERE, "results.json"))


if __name__ == "__main__":
    main()
