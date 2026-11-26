"""
Baseline Models
===============
* **XGBoost** (tabular-only)
* **Random Forest** (tabular-only)
* **Logistic Regression** (tabular-only)
* **ImageOnlyCNN** – fine-tuned EfficientNet-B0 (image-only)
"""

import sys
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import ImageEncoder


# ---------------------------------------------------------------------------
# Image-only CNN baseline
# ---------------------------------------------------------------------------
class ImageOnlyCNN(nn.Module):
    """Standalone CNN that uses only the ultrasound image."""

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        embedding_dim: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = ImageEncoder(embedding_dim, backbone, pretrained)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(images)).squeeze(1)


# ---------------------------------------------------------------------------
# Scikit-learn / XGBoost tabular baselines
# ---------------------------------------------------------------------------
def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
) -> XGBClassifier:
    """Train an XGBoost classifier on tabular features."""
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=seed,
        eval_metric="logloss",
        verbosity=0,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> RandomForestClassifier:
    """Train a Random Forest on tabular features."""
    model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> LogisticRegression:
    """Train Logistic Regression on tabular features."""
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(X_train, y_train)
    return model

