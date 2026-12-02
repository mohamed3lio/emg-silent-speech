"""Small classifiers written with numpy only (no scikit-learn needed)."""
from __future__ import annotations

import numpy as np


class Standardizer:
    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-9
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LDA:
    """Linear discriminant analysis with covariance shrinkage."""

    def __init__(self, shrinkage=0.10):
        self.shrinkage = shrinkage

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        d = X.shape[1]
        mus = np.stack([X[y == c].mean(axis=0) for c in self.classes_])
        S = np.zeros((d, d))
        for c, m in zip(self.classes_, mus):
            D = X[y == c] - m
            S += D.T @ D
        S /= max(1, X.shape[0] - len(self.classes_))
        S = (1 - self.shrinkage) * S + self.shrinkage * np.mean(np.diag(S)) * np.eye(d)
        self.prior_ = np.array([np.mean(y == c) for c in self.classes_])
        self.W_ = np.linalg.solve(S, mus.T)
        self.b_ = -0.5 * np.sum(mus.T * self.W_, axis=0) + np.log(self.prior_ + 1e-12)
        return self

    def decision(self, X):
        return X @ self.W_ + self.b_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision(X), axis=1)]

    def predict_proba(self, X):
        d = self.decision(X)
        d = d - d.max(axis=1, keepdims=True)
        p = np.exp(d)
        return p / p.sum(axis=1, keepdims=True)


class KNN:
    def __init__(self, k=7):
        self.k = k

    def fit(self, X, y):
        self.X_ = X
        self.y_ = np.asarray(y)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        out = []
        for row in X:
            d = np.sum((self.X_ - row) ** 2, axis=1)
            idx = np.argpartition(d, self.k)[: self.k]
            vals, counts = np.unique(self.y_[idx], return_counts=True)
            out.append(vals[np.argmax(counts)])
        return np.array(out, dtype=object)


def confusion(y_true, y_pred, labels=None):
    labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    idx = {l: i for i, l in enumerate(labels)}
    M = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[idx[t], idx[p]] += 1
    return labels, M


def grouped_folds(groups, k=5, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    for part in np.array_split(uniq, k):
        test = np.isin(groups, part)
        yield ~test, test
