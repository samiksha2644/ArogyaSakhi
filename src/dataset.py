"""
PCOS Multimodal Dataset
=======================
Data loading, CLAHE ultrasound preprocessing, tabular cleaning,
class-aligned synthetic pairing, and synthetic data generation.
"""

import hashlib
import os
from typing import Dict, List, Optional, Set, Tuple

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
    if not pos_imgs or not neg_imgs:
        raise ValueError(
            f"Need both positive and negative images for pairing "
            f"(got pos={len(pos_imgs)}, neg={len(neg_imgs)})."
        )
    rng.shuffle(pos_imgs)
    rng.shuffle(neg_imgs)

    paired: List[str] = []
    pos_idx, neg_idx = 0, 0
    for lab in tabular_labels:
        if lab == 1:
            paired.append(pos_imgs[pos_idx % len(pos_imgs)])
            pos_idx += 1
        else:
            paired.append(neg_imgs[neg_idx % len(neg_imgs)])
            neg_idx += 1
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
# Real data discovery, deduplication, and zero-leakage loading
# ---------------------------------------------------------------------------
def discover_tabular_file(data_dir: str = "data") -> str:
    """Locate the tabular ``.xlsx`` or ``.csv`` file inside *data_dir*."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    candidates = sorted(
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.lower().endswith((".xlsx", ".csv")) and not f.startswith("~$")
    )
    if not candidates:
        raise FileNotFoundError(
            f"No .xlsx or .csv tabular file found in '{data_dir}'."
        )
    return candidates[0]


def _file_md5(path: str, chunk_size: int = 65536) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ultrasound_paths(image_dir: str) -> Tuple[List[str], np.ndarray]:
    """Recursively scan *image_dir* (e.g. ``data/ultrasound/train`` and
    ``test``) for ``infected`` (1) and ``notinfected`` / ``uninfected`` (0)
    images, deduplicating identical file hashes to prevent split leakage.
    """
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Ultrasound directory not found: {image_dir}")

    seen_hashes: Set[str] = set()
    paths: List[str] = []
    labels: List[int] = []
    duplicates = 0

    for root, _, files in os.walk(image_dir):
        folder = os.path.basename(root).strip().lower()
        if folder == "infected":
            lbl = 1
        elif folder in ("notinfected", "uninfected", "not_infected"):
            lbl = 0
        else:
            continue

        for fname in sorted(files):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            fpath = os.path.join(root, fname)
            digest = _file_md5(fpath)
            if digest in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(digest)
            paths.append(fpath)
            labels.append(lbl)

    if not paths:
        raise FileNotFoundError(
            f"No ultrasound images found under '{image_dir}' in "
            f"'infected/' or 'notinfected/'/'uninfected/' subdirectories."
        )
    if duplicates > 0:
        print(f"  Deduplicated {duplicates} identical ultrasound image(s).")
    return paths, np.array(labels, dtype=np.int64)


def load_and_preprocess_images(
    paths: List[str],
    img_size: int = 224,
) -> torch.Tensor:
    """Read, CLAHE-enhance, denoise, resize, and stack images into ``[N, 3, H, W]``."""
    processed: List[np.ndarray] = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        img = preprocess_ultrasound(img, (img_size, img_size))
        img = img.astype(np.float32) / 255.0
        processed.append(np.transpose(img, (2, 0, 1)))
    return torch.from_numpy(np.stack(processed))


def _read_tabular_dataframe(tabular_path: str) -> pd.DataFrame:
    """Read Kaggle PCOS ``.xlsx`` (preferring ``Full_new`` sheet) or ``.csv``."""
    if tabular_path.lower().endswith(".xlsx"):
        xl = pd.ExcelFile(tabular_path)
        sheet = "Full_new" if "Full_new" in xl.sheet_names else xl.sheet_names[0]
        df = pd.read_excel(xl, sheet_name=sheet)
    else:
        df = pd.read_csv(tabular_path)
    df.columns = [str(c).strip() for c in df.columns]
    # Drop trailing empty 'Unnamed: ...' columns common in Kaggle PCOS exports
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df


def load_raw_real_data(
    data_dir: str = "data",
    csv_path: Optional[str] = None,
    image_dir: Optional[str] = None,
    target_col: str = "PCOS (Y/N)",
) -> Tuple[pd.DataFrame, np.ndarray, List[str], np.ndarray, List[str]]:
    """Load raw tabular DataFrame + deduplicated ultrasound paths without
    fitting scalers or pairing across splits (zero data leakage).
    """
    tab_path = (
        csv_path
        if csv_path and os.path.exists(csv_path)
        else discover_tabular_file(data_dir)
    )
    df = _read_tabular_dataframe(tab_path)
    if target_col not in df.columns:
        raise KeyError(
            f"Target column '{target_col}' not found in {tab_path}. "
            f"Available: {list(df.columns)}"
        )

    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    labels_arr = df[target_col].values.astype(np.int64)
    feat_cols = [
        c
        for c in df.columns
        if c not in (target_col, "Sl. No", "Patient File No.")
    ]
    df_feat = df[feat_cols].apply(pd.to_numeric, errors="coerce")

    if image_dir and os.path.isdir(image_dir):
        img_root = image_dir
    else:
        img_root = ""
        for candidate in ("ultrasound", "utlrasound", "images"):
            cand_path = os.path.join(data_dir, candidate)
            if os.path.isdir(cand_path):
                img_root = cand_path
                break
        if not img_root:
            img_root = os.path.join(data_dir, "ultrasound")

    img_paths, img_labels = load_ultrasound_paths(img_root)
    return df_feat, labels_arr, img_paths, img_labels, feat_cols


def load_real_data(
    csv_path: Optional[str] = None,
    image_dir: Optional[str] = None,
    target_col: str = "PCOS (Y/N)",
    img_size: int = 224,
    data_dir: str = "data",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """Convenience wrapper that loads, scales, and pairs real data."""
    df_feat, labels_arr, img_paths, img_labels, feat_cols = load_raw_real_data(
        data_dir=data_dir,
        csv_path=csv_path,
        image_dir=image_dir,
        target_col=target_col,
    )
    tabular_np = TabularPreprocessor().fit_transform(df_feat)
    paired_paths, final_labels = class_stratified_pairing(
        labels_arr, img_paths, img_labels
    )
    img_tensor = load_and_preprocess_images(paired_paths, img_size=img_size)
    return (
        img_tensor,
        torch.from_numpy(tabular_np),
        torch.from_numpy(final_labels.astype(np.float32)),
        feat_cols,
    )

