"""
Shared evaluation helpers: metrics and source-train-only normalization.

Metrics: accuracy, macro F1, per-class F1, and the confusion matrix.
Normalization is fit on the SOURCE TRAINING data only, then applied to validation / test /
target inputs — never fit on test data. This matches the spec's rule that statistical
normalization belongs to the experiment code, not the saved preprocessing.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from config import N_CLASSES, ID_TO_LABEL


def compute_metrics(y_true, y_pred):
    """Return a dict of accuracy, macro F1, and per-class F1."""
    per_class = f1_score(y_true, y_pred, labels=list(range(N_CLASSES)),
                         average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(N_CLASSES)),
                                   average="macro", zero_division=0)),
        "per_class_f1": {ID_TO_LABEL[i]: float(per_class[i]) for i in range(N_CLASSES)},
        "confusion": confusion_matrix(y_true, y_pred,
                                      labels=list(range(N_CLASSES))).tolist(),
    }


class FeatureStandardizer:
    """Standardize feature vectors using statistics fit on source-train only."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_


class ChannelStandardizer:
    """Standardize raw windows (N, T, 3) per channel using source-train statistics."""

    def fit(self, X):
        # stats over all samples and timesteps, per channel
        self.mean_ = X.reshape(-1, X.shape[-1]).mean(axis=0)
        self.std_ = X.reshape(-1, X.shape[-1]).std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_


def aggregate_over_seeds(per_seed_metrics):
    """Given a list of metric dicts (one per seed), return mean and std of acc / macro F1."""
    acc = np.array([m["accuracy"] for m in per_seed_metrics])
    mf1 = np.array([m["macro_f1"] for m in per_seed_metrics])
    return {
        "accuracy_mean": float(acc.mean()), "accuracy_std": float(acc.std(ddof=0)),
        "macro_f1_mean": float(mf1.mean()), "macro_f1_std": float(mf1.std(ddof=0)),
        "n_seeds": len(per_seed_metrics),
    }
