"""
Baseline model definitions: Random Forest (features) and 1D CNN (raw windows).

Kept deliberately simple. Both expose a uniform fit/predict interface so the experiment
runner can treat them the same way. Normalization is handled by the caller (fit on
source-train only) before data reaches these models.
"""
from __future__ import annotations
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from config import N_CLASSES
from src.evaluation import ChannelStandardizer, FeatureStandardizer
from src.features import features_for_windows

# PyTorch is only needed for the CNN; import lazily so RF-only runs don't require it.
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- Random Forest
class RandomForestBaseline:
    """Random Forest over the shared 21-dim feature vectors."""

    def __init__(self, n_estimators=300, random_state=0):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1,
        )
        self.standardizer = None   # set by the runner (fit on source-train features)

    @staticmethod
    def extract(X_windows):
        return features_for_windows(X_windows)

    def fit(self, F_train, y_train):
        self.clf.fit(F_train, y_train)
        return self

    def predict(self, F):
        return self.clf.predict(F)


# --------------------------------------------------------------------------- 1D CNN
class CNN1D(nn.Module):
    """Small 1D CNN over raw accelerometer windows, input shape (batch, 3, T)."""

    def __init__(self, n_classes=N_CLASSES, in_ch=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, padding=2), nn.ReLU(), nn.BatchNorm1d(32),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(), nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm1d(64),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x):
        z = self.net(x).squeeze(-1)
        return self.classifier(z)


class CNNBaseline:
    """Trainer wrapper around CNN1D with a uniform fit/predict interface.

    Expects raw windows (N, T, 3); transposes to (N, 3, T) for the conv layers.
    """

    def __init__(self, n_classes=N_CLASSES, epochs=30, batch_size=128, lr=1e-3, seed=0):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None

    def _to_tensor(self, X):
        # (N, T, 3) -> (N, 3, T)
        return torch.tensor(np.transpose(X, (0, 2, 1)), dtype=torch.float32)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.model = CNN1D().to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()

        Xt = self._to_tensor(X_train).to(self.device)
        yt = torch.tensor(y_train, dtype=torch.long).to(self.device)
        n = len(Xt)

        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                out = self.model(Xt[idx])
                loss = loss_fn(out, yt[idx])
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        Xt = self._to_tensor(X).to(self.device)
        logits = self.model(Xt)
        return logits.argmax(dim=1).cpu().numpy()


def load_baseline(artifact_dir):
    """Restore a source-trained model and its fitted normalization."""
    details = json.loads((artifact_dir / "training.json").read_text(encoding="utf-8"))
    if "feature_order" in details:
        model = RandomForestBaseline(random_state=details["seed"])
        model.clf = joblib.load(artifact_dir / "model.joblib")
        standardizer = FeatureStandardizer()
        dtype = np.float64
    else:
        model = CNNBaseline(seed=details["seed"], **details["settings"])
        model.model = CNN1D().to(model.device)
        weights = torch.load(artifact_dir / "model.pt", map_location=model.device, weights_only=True)
        model.model.load_state_dict(weights)
        model.model.eval()
        standardizer = ChannelStandardizer()
        dtype = np.float32
    standardizer.mean_ = np.array(details["mean"], dtype=dtype)
    standardizer.std_ = np.array(details["std"], dtype=dtype)
    return model, standardizer


def predict_windows(model, standardizer, windows):
    """Predict from raw (N, 100, 3) windows with a fitted standardizer."""
    inputs = model.extract(windows) if isinstance(model, RandomForestBaseline) else windows
    return model.predict(standardizer.transform(inputs))
