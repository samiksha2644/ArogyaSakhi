"""
PCOS Multimodal Dataset
=======================
Data loading, CLAHE ultrasound preprocessing, tabular cleaning,
class-aligned synthetic pairing, and synthetic data generation.
"""

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# 44 clinical / hormonal features matching the standard Kaggle PCOS dataset
# ---------------------------------------------------------------------------
TABULAR_FEATURE_NAMES: List[str] = [
    "Age", "Weight_Kg", "Height_Cm", "BMI", "Blood_Group", "Pulse_Rate",
    "RR_breaths_min", "Hb_g_dl", "Cycle_R_I", "Cycle_Length_days",
    "Marriage_Status", "Pregnant", "No_of_Abortions", "FSH_mIU_mL",
    "LH_mIU_mL", "FSH_LH_Ratio", "Hip_inch", "Waist_inch",
    "Waist_Hip_Ratio", "TSH_mIU_L", "AMH_ng_mL", "PRL_ng_mL",
    "Vit_D3_ng_mL", "PRG_ng_mL", "RBS_mg_dl", "Weight_Gain_Y_N",
    "Hair_Growth_Y_N", "Skin_Darkening_Y_N", "Hair_Loss_Y_N",
    "Pimples_Y_N", "Fast_Food_Y_N", "Reg_Exercise_Y_N",
    "BP_Systolic_mmHg", "BP_Diastolic_mmHg", "Follicle_No_L",
    "Follicle_No_R", "Avg_F_Size_L_mm", "Avg_F_Size_R_mm",
    "Endometrium_mm", "Fasting_Glucose_mg_dl", "Insulin_uIU_mL",
    "HOMA_IR", "Testosterone_ng_dl", "Hirsutism_mFG_Score",
]


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Set all random seeds for deterministic reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Ultrasound image pre-processing
# ---------------------------------------------------------------------------
def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization."""
    if len(image.shape) == 3 and image.shape[2] == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l_ch = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image)


def preprocess_ultrasound(
    image: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Full pipeline: CLAHE → denoising → resize to *target_size*."""
    image = apply_clahe(image)
    if len(image.shape) == 3 and image.shape[2] == 3:
        image = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    else:
        image = cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
    return cv2.resize(image, target_size)


# ---------------------------------------------------------------------------
# Tabular pre-processing
# ---------------------------------------------------------------------------
class TabularPreprocessor:
    """Median imputation + StandardScaler for clinical features."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.medians: Optional[pd.Series] = None

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        self.medians = df.median(numeric_only=True)
        self.scaler.fit(df.fillna(self.medians).values)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.medians is not None, "Call fit() first."
        return self.scaler.transform(df.fillna(self.medians).values).astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        self.fit(df)
        return self.transform(df)


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------
class PCOSMultimodalDataset(Dataset):
    """Returns ``(image, tabular, label)`` tuples."""

    def __init__(
        self,
        images: torch.Tensor,
        tabular: torch.Tensor,
        labels: torch.Tensor,
        transform=None,
    ) -> None:
        self.images = images
        self.tabular = tabular
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.tabular[idx], self.labels[idx]


# ---------------------------------------------------------------------------
# Synthetic data generation (--synthetic-dry-run)
# ---------------------------------------------------------------------------
def generate_synthetic_data(
    n_samples: int = 200,
    n_features: int = 44,
    img_size: int = 224,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """Create dummy multimodal data for end-to-end pipeline testing."""
    set_seed(seed)
    rng = np.random.RandomState(seed)

    # Balanced binary labels
    n_pos = n_samples // 2
    n_neg = n_samples - n_pos
    labels = np.concatenate([np.zeros(n_neg), np.ones(n_pos)])
    labels = labels[rng.permutation(n_samples)]

    # Tabular – some features correlate with the label
    tabular = rng.randn(n_samples, n_features).astype(np.float32)
    for i in range(min(10, n_features)):
        tabular[:, i] += labels * (1.5 + 0.5 * i / n_features)

    # Images – subtle per-class brightness shift
    images = rng.randn(n_samples, 3, img_size, img_size).astype(np.float32) * 0.5
    images[labels == 1] += 0.15

    feat_names = (
        TABULAR_FEATURE_NAMES[:n_features]
        if n_features <= len(TABULAR_FEATURE_NAMES)
        else TABULAR_FEATURE_NAMES
        + [f"Feature_{i}" for i in range(len(TABULAR_FEATURE_NAMES), n_features)]
    )

    return (
        torch.from_numpy(images),
        torch.from_numpy(tabular),
        torch.from_numpy(labels.astype(np.float32)),
        feat_names,
    )


# ---------------------------------------------------------------------------
# Class-stratified pairing (real data)
# ---------------------------------------------------------------------------
def class_stratified_pairing(
    tabular_labels: np.ndarray,
    image_paths: List[str],
    image_labels: np.ndarray,
    seed: int = 42,
) -> Tuple[List[str], np.ndarray]:
    """Pair each tabular row with an image of the same class (within-split)."""
    rng = np.random.RandomState(seed)

    pos_imgs = [p for p, l in zip(image_paths, image_labels) if l == 1]
    neg_imgs = [p for p, l in zip(image_paths, image_labels) if l == 0]
    rng.shuffle(pos_imgs)
    rng.shuffle(neg_imgs)

    paired: List[str] = []
    for lab in tabular_labels:
        if lab == 1:
            paired.append(pos_imgs[len(paired) % len(pos_imgs)])
        else:
            paired.append(neg_imgs[len(paired) % len(neg_imgs)])
    return paired, tabular_labels.copy()


# ---------------------------------------------------------------------------
# Stratified K-Fold
# ---------------------------------------------------------------------------
def get_stratified_folds(
    labels: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return list of ``(train_idx, val_idx)`` arrays."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(labels)), labels))


# ---------------------------------------------------------------------------
# Real data loader
# ---------------------------------------------------------------------------
def load_real_data(
    csv_path: str,
    image_dir: str,
    target_col: str = "PCOS (Y/N)",
    img_size: int = 224,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """Load Kaggle PCOS tabular CSV + ultrasound image directories."""
    df = pd.read_csv(csv_path)
    labels_arr = df[target_col].values.astype(np.float32)
    feat_cols = [
        c
        for c in df.columns
        if c not in (target_col, "Sl. No", "Patient File No.")
    ]
    df_feat = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    tabular_np = TabularPreprocessor().fit_transform(df_feat)

    infected = sorted(
        os.path.join(image_dir, "infected", f)
        for f in os.listdir(os.path.join(image_dir, "infected"))
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    notinfected = sorted(
        os.path.join(image_dir, "notinfected", f)
        for f in os.listdir(os.path.join(image_dir, "notinfected"))
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    img_paths = infected + notinfected
    img_labels = np.array([1] * len(infected) + [0] * len(notinfected))

    paired_paths, final_labels = class_stratified_pairing(
        labels_arr.astype(int), img_paths, img_labels
    )

    processed = []
    for p in paired_paths:
        img = cv2.imread(p)
        if img is None:
            img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        img = preprocess_ultrasound(img, (img_size, img_size))
        img = img.astype(np.float32) / 255.0
        processed.append(np.transpose(img, (2, 0, 1)))

    return (
        torch.from_numpy(np.stack(processed)),
        torch.from_numpy(tabular_np),
        torch.from_numpy(final_labels.astype(np.float32)),
        feat_cols,
    )

