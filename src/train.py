"""
Training Pipeline
=================
Stratified 5-fold CV with Focal / BCE loss, early stopping, checkpoint
saving, baseline training, and full evaluation + XAI + ONNX export via
the ``--synthetic-dry-run`` flag.
"""

import argparse
import copy
import json
import os
import pickle
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

# Local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import (
    PCOSMultimodalDataset,
    TabularPreprocessor,
    class_stratified_pairing,
    generate_synthetic_data,
    get_stratified_folds,
    load_and_preprocess_images,
    load_raw_real_data,
    set_seed,
)
from models import MultimodalPCOSNet
from baselines import (
    ImageOnlyCNN,
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------
class FocalLoss(nn.Module):
    """Binary Focal Loss for class-imbalanced data."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        return (self.alpha * (1.0 - pt) ** self.gamma * bce).mean()


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------
class EarlyStopping:
    """Stop training when validation AUC stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 0.001) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_score: Optional[float] = None
        self.counter: int = 0
        self.early_stop: bool = False

    def __call__(self, score: float) -> bool:
        """Returns ``True`` when *score* is a new best."""
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False


# ---------------------------------------------------------------------------
# Training / prediction helpers
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    is_multimodal: bool = True,
) -> float:
    """Train for one epoch; returns mean loss."""
    model.train()
    total_loss = 0.0
    n_samples = 0
    for batch in loader:
        imgs, tabs, labels = (b.to(device) for b in batch)
        if is_multimodal:
            logits = model(imgs, tabs)
        else:
            logits = model(imgs)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        n_samples += labels.size(0)
    return total_loss / max(n_samples, 1)


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    is_multimodal: bool = True,
    mask_image: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(probabilities, labels)`` as 1-D NumPy arrays."""
    model.eval()
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for batch in loader:
        imgs, tabs, labels = (b.to(device) for b in batch)
        if is_multimodal:
            logits = model(imgs, tabs, mask_image=mask_image)
        else:
            logits = model(imgs)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def _safe_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    if len(np.unique(labels.astype(int))) < 2:
        return 0.5
    return float(roc_auc_score(labels, probs))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PCOS Multimodal Detection – Training")
    p.add_argument(
        "--synthetic-dry-run",
        action="store_true",
        help="Run with synthetic data for end-to-end pipeline verification",
    )
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--csv-path", type=str, default=None)
    p.add_argument("--image-dir", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument(
        "--backbone",
        type=str,
        default="efficientnet_b0",
        choices=["efficientnet_b0", "mobilenet_v2"],
    )
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:  # noqa: C901 – deliberately monolithic for readability
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Data ──────────────────────────────────────────────────────────────
    if args.synthetic_dry_run:
        args.epochs = 3
        args.folds = 2
        args.patience = 2
        images, tabular, labels, feature_names = generate_synthetic_data(
            n_samples=120, seed=args.seed
        )
        print(
            f"✓ Synthetic data: {images.shape[0]} samples, "
            f"{tabular.shape[1]} features, images {list(images.shape[1:])}"
        )
        n_features = tabular.shape[1]
        folds = get_stratified_folds(
            labels.numpy().astype(int), n_splits=args.folds, seed=args.seed
        )
        img_folds = None
    else:
        df_feat, raw_labels, img_paths, img_labels, feature_names = load_raw_real_data(
            data_dir=args.data_dir,
            csv_path=args.csv_path,
            image_dir=args.image_dir,
        )
        print(
            f"✓ Loaded raw real data: {len(raw_labels)} tabular records, "
            f"{len(feature_names)} features, {len(img_paths)} unique ultrasound images"
        )
        n_features = len(feature_names)
        folds = get_stratified_folds(raw_labels, n_splits=args.folds, seed=args.seed)
        img_folds = get_stratified_folds(img_labels, n_splits=args.folds, seed=args.seed)

    # Output directories
    for d in ("checkpoints", "baselines", "plots", "gradcam", "shap", "onnx"):
        os.makedirs(os.path.join(args.output_dir, d), exist_ok=True)

    with open(os.path.join(args.output_dir, "checkpoints", "feature_names.json"), "w") as f:
        json.dump(feature_names, f, indent=2)

    # ── Results accumulators ─────────────────────────────────────────────
    model_names: List[str] = [
        "Multimodal (Full)",
        "Multimodal (No Image)",
        "CNN-Only (Image)",
        "XGBoost (Tabular)",
        "Random Forest (Tabular)",
        "Logistic Regression (Tabular)",
    ]
    all_probs: Dict[str, List[np.ndarray]] = {m: [] for m in model_names}
    all_labels_dict: Dict[str, List[np.ndarray]] = {m: [] for m in model_names}

    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    last_mm_model: Optional[MultimodalPCOSNet] = None
    last_val_ds: Optional[PCOSMultimodalDataset] = None
    last_val_tab: Optional[torch.Tensor] = None
    last_val_lbls: Optional[torch.Tensor] = None

    # ── K-Fold Training ──────────────────────────────────────────────────
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        print(f"\n{'=' * 60}")
        print(f"  FOLD {fold_idx + 1}/{args.folds}  "
              f"(train={len(train_idx)}, val={len(val_idx)})")
        print(f"{'=' * 60}")

        if args.synthetic_dry_run:
            tr_img, tr_tab, tr_lbl = images[train_idx], tabular[train_idx], labels[train_idx]
            va_img, va_tab, va_lbl = images[val_idx], tabular[val_idx], labels[val_idx]
        else:
            # Zero-leakage per-fold tabular scaling
            prep = TabularPreprocessor()
            tr_tab_np = prep.fit_transform(df_feat.iloc[train_idx])
            va_tab_np = prep.transform(df_feat.iloc[val_idx])
            with open(
                os.path.join(
                    args.output_dir,
                    "checkpoints",
                    f"tabular_preprocessor_fold{fold_idx}.pkl",
                ),
                "wb",
            ) as f:
                pickle.dump(prep, f)

            # Zero-leakage per-fold class-stratified ultrasound pairing
            assert img_folds is not None
            img_tr_idx, img_va_idx = img_folds[fold_idx]
            tr_img_paths_pool = [img_paths[i] for i in img_tr_idx]
            va_img_paths_pool = [img_paths[i] for i in img_va_idx]
            tr_paired, tr_lbl_np = class_stratified_pairing(
                raw_labels[train_idx],
                tr_img_paths_pool,
                img_labels[img_tr_idx],
                seed=args.seed + fold_idx,
            )
            va_paired, va_lbl_np = class_stratified_pairing(
                raw_labels[val_idx],
                va_img_paths_pool,
                img_labels[img_va_idx],
                seed=args.seed + 100 + fold_idx,
            )
            tr_img = load_and_preprocess_images(tr_paired)
            va_img = load_and_preprocess_images(va_paired)
            tr_tab = torch.from_numpy(tr_tab_np)
            va_tab = torch.from_numpy(va_tab_np)
            tr_lbl = torch.from_numpy(tr_lbl_np.astype(np.float32))
            va_lbl = torch.from_numpy(va_lbl_np.astype(np.float32))

        train_ds = PCOSMultimodalDataset(tr_img, tr_tab, tr_lbl)
        val_ds = PCOSMultimodalDataset(va_img, va_tab, va_lbl)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False
        )

        # ── Multimodal ───────────────────────────────────────────────────
        print("\n  [Multimodal Fusion]")
        mm = MultimodalPCOSNet(
            tabular_input_dim=n_features,
            backbone=args.backbone,
            pretrained=not args.synthetic_dry_run,
        ).to(device)
        opt = torch.optim.AdamW(mm.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        es = EarlyStopping(patience=args.patience)
        best_state = None

        for ep in range(args.epochs):
            loss = train_one_epoch(mm, train_loader, criterion, opt, device, True)
            probs, lbls = predict(mm, val_loader, device, True)
            auc = _safe_auc(lbls, probs)
            sched.step()
            improved = es(auc)
            if improved:
                best_state = copy.deepcopy(mm.state_dict())
            tag = " *" if improved else ""
            print(f"    Epoch {ep + 1:3d}  loss={loss:.4f}  val_AUC={auc:.4f}{tag}")
            if es.early_stop:
                print("    Early stopping triggered.")
                break

        if best_state is not None:
            mm.load_state_dict(best_state)
        torch.save(
            mm.state_dict(),
            os.path.join(args.output_dir, "checkpoints", f"multimodal_fold{fold_idx}.pt"),
        )

        p_full, l_full = predict(mm, val_loader, device, True, mask_image=False)
        all_probs["Multimodal (Full)"].append(p_full)
        all_labels_dict["Multimodal (Full)"].append(l_full)

        p_noimg, l_noimg = predict(mm, val_loader, device, True, mask_image=True)
        all_probs["Multimodal (No Image)"].append(p_noimg)
        all_labels_dict["Multimodal (No Image)"].append(l_noimg)

        # ── CNN-Only ─────────────────────────────────────────────────────
        print("\n  [CNN-Only Baseline]")
        cnn = ImageOnlyCNN(
            backbone=args.backbone,
            pretrained=not args.synthetic_dry_run,
        ).to(device)
        cnn_opt = torch.optim.AdamW(cnn.parameters(), lr=args.lr, weight_decay=1e-4)
        cnn_es = EarlyStopping(patience=args.patience)
        cnn_best = None

        for ep in range(args.epochs):
            loss = train_one_epoch(cnn, train_loader, criterion, cnn_opt, device, False)
            probs, lbls = predict(cnn, val_loader, device, False)
            auc = _safe_auc(lbls, probs)
            if cnn_es(auc):
                cnn_best = copy.deepcopy(cnn.state_dict())
            print(f"    Epoch {ep + 1:3d}  loss={loss:.4f}  val_AUC={auc:.4f}")
            if cnn_es.early_stop:
                break

        if cnn_best is not None:
            cnn.load_state_dict(cnn_best)
        torch.save(
            cnn.state_dict(),
            os.path.join(args.output_dir, "checkpoints", f"cnn_fold{fold_idx}.pt"),
        )

        p_cnn, l_cnn = predict(cnn, val_loader, device, False)
        all_probs["CNN-Only (Image)"].append(p_cnn)
        all_labels_dict["CNN-Only (Image)"].append(l_cnn)

        # ── Tabular baselines ────────────────────────────────────────────
        print("\n  [Tabular Baselines]")
        X_tr = tr_tab.numpy()
        y_tr = tr_lbl.numpy().astype(int)
        X_val = va_tab.numpy()
        y_val = va_lbl.numpy().astype(int)

        xgb = train_xgboost(X_tr, y_tr, X_val, y_val, args.seed)
        p_xgb = xgb.predict_proba(X_val)[:, 1]
        all_probs["XGBoost (Tabular)"].append(p_xgb)
        all_labels_dict["XGBoost (Tabular)"].append(y_val.astype(float))
        with open(
            os.path.join(args.output_dir, "baselines", f"xgboost_fold{fold_idx}.pkl"),
            "wb",
        ) as f:
            pickle.dump(xgb, f)

        rf = train_random_forest(X_tr, y_tr, args.seed)
        p_rf = rf.predict_proba(X_val)[:, 1]
        all_probs["Random Forest (Tabular)"].append(p_rf)
        all_labels_dict["Random Forest (Tabular)"].append(y_val.astype(float))

        lr_m = train_logistic_regression(X_tr, y_tr, args.seed)
        p_lr = lr_m.predict_proba(X_val)[:, 1]
        all_probs["Logistic Regression (Tabular)"].append(p_lr)
        all_labels_dict["Logistic Regression (Tabular)"].append(y_val.astype(float))

        print(f"    XGBoost AUC:  {_safe_auc(y_val, p_xgb):.4f}")
        print(f"    RF AUC:       {_safe_auc(y_val, p_rf):.4f}")
        print(f"    LR AUC:       {_safe_auc(y_val, p_lr):.4f}")

        last_mm_model = mm
        last_val_ds = val_ds
        last_val_tab = va_tab
        last_val_lbls = va_lbl

    # ── Evaluation Report ────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  EVALUATION & OUTPUTS")
    print(f"{'=' * 60}")

    from evaluate import generate_evaluation_report

    generate_evaluation_report(all_probs, all_labels_dict, model_names, args.output_dir)

    # ── Explainability ───────────────────────────────────────────────────
    print("\n  [Explainability]")
    try:
        from explainability import generate_gradcam_heatmaps, generate_shap_explanations

        assert (
            last_mm_model is not None
            and last_val_ds is not None
            and last_val_tab is not None
            and last_val_lbls is not None
        )
        generate_gradcam_heatmaps(
            last_mm_model, last_val_ds, device, args.output_dir, n_samples=4
        )
        generate_shap_explanations(
            last_mm_model,
            last_val_tab,
            last_val_lbls,
            feature_names,
            device,
            args.output_dir,
            n_background=min(10, len(last_val_tab)),
            n_explain=min(5, len(last_val_tab)),
        )
    except Exception as e:
        print(f"  ⚠ Explainability error (non-fatal): {e}")

    # ── ONNX Export ──────────────────────────────────────────────────────
    print("\n  [ONNX Export]")
    try:
        from export_onnx import export_and_benchmark

        assert last_mm_model is not None
        export_and_benchmark(last_mm_model, n_features, device, args.output_dir)
    except Exception as e:
        print(f"  ⚠ ONNX export error (non-fatal): {e}")

    # ── Done ─────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  ✓ PIPELINE COMPLETED SUCCESSFULLY")
    print(f"  All outputs saved to: {os.path.abspath(args.output_dir)}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()

