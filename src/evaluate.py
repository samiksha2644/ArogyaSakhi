"""
Evaluation
==========
Metrics computation, ROC-AUC comparison curves, confusion matrices,
and ``results_summary.csv`` generation.
"""

import argparse
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Return a dict of Accuracy, Precision, Recall, Specificity, F1,
    ROC-AUC, and Brier Score."""
    y_pred = (y_prob >= threshold).astype(int)
    y_int = y_true.astype(int)

    cm = confusion_matrix(y_int, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    auc = (
        roc_auc_score(y_int, y_prob) if len(np.unique(y_int)) > 1 else 0.5
    )

    return {
        "Accuracy": accuracy_score(y_int, y_pred),
        "Precision": precision_score(y_int, y_pred, zero_division=0),
        "Recall": recall_score(y_int, y_pred, zero_division=0),
        "Specificity": specificity,
        "F1": f1_score(y_int, y_pred, zero_division=0),
        "ROC-AUC": auc,
        "Brier Score": brier_score_loss(y_int, y_prob),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_roc_comparison(
    all_probs: Dict[str, List[np.ndarray]],
    all_labels: Dict[str, List[np.ndarray]],
    model_names: List[str],
    save_path: str,
) -> None:
    """Single figure with one ROC curve per model."""
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.cm.Set1(np.linspace(0, 1, max(len(model_names), 3)))

    for idx, name in enumerate(model_names):
        probs = np.concatenate(all_probs[name])
        labels = np.concatenate(all_labels[name]).astype(int)
        if len(np.unique(labels)) < 2:
            continue
        fpr, tpr, _ = roc_curve(labels, probs)
        auc_val = roc_auc_score(labels, probs)
        ax.plot(fpr, tpr, color=cmap[idx], lw=2,
                label=f"{name} (AUC = {auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ ROC comparison → {save_path}")


def plot_confusion_matrices(
    all_probs: Dict[str, List[np.ndarray]],
    all_labels: Dict[str, List[np.ndarray]],
    model_names: List[str],
    save_dir: str,
) -> None:
    """One confusion-matrix heatmap per model."""
    for name in model_names:
        probs = np.concatenate(all_probs[name])
        labels = np.concatenate(all_labels[name]).astype(int)
        preds = (probs >= 0.5).astype(int)
        cm = confusion_matrix(labels, preds, labels=[0, 1])

        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["Non-PCOS", "PCOS"],
            yticklabels=["Non-PCOS", "PCOS"],
        )
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Actual", fontsize=11)
        ax.set_title(f"Confusion Matrix – {name}", fontsize=12, fontweight="bold")
        fig.tight_layout()

        safe = name.replace(" ", "_").replace("(", "").replace(")", "").lower()
        fig.savefig(
            os.path.join(save_dir, f"cm_{safe}.png"), dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

    print(f"  ✓ Confusion matrices → {save_dir}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def generate_evaluation_report(
    all_probs: Dict[str, List[np.ndarray]],
    all_labels: Dict[str, List[np.ndarray]],
    model_names: List[str],
    output_dir: str,
) -> pd.DataFrame:
    """Generate results CSV, ROC comparison, and confusion matrices."""
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    rows = []
    for name in model_names:
        probs = np.concatenate(all_probs[name])
        labels = np.concatenate(all_labels[name])
        metrics = compute_metrics(labels, probs)
        metrics["Model"] = name
        rows.append(metrics)

    cols = [
        "Model", "Accuracy", "Precision", "Recall",
        "Specificity", "F1", "ROC-AUC", "Brier Score",
    ]
    df = pd.DataFrame(rows)[cols]

    csv_path = os.path.join(output_dir, "results_summary.csv")
    df.to_csv(csv_path, index=False)

    print("\n  ╔═══════════════════════════════════════════════════════════╗")
    print("  ║                    RESULTS SUMMARY                       ║")
    print("  ╚═══════════════════════════════════════════════════════════╝")
    print(df.to_string(index=False, float_format="%.4f"))
    print(f"\n  ✓ CSV → {csv_path}")

    plot_roc_comparison(all_probs, all_labels, model_names,
                        os.path.join(plots_dir, "roc_comparison.png"))
    plot_confusion_matrices(all_probs, all_labels, model_names, plots_dir)
    return df


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PCOS Evaluation (standalone)")
    parser.add_argument("--synthetic-dry-run", action="store_true")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.synthetic_dry_run:
        from dataset import (
            PCOSMultimodalDataset,
            generate_synthetic_data,
            get_stratified_folds,
            set_seed,
        )
        from models import MultimodalPCOSNet
        from baselines import (
            ImageOnlyCNN, train_xgboost, train_random_forest,
            train_logistic_regression,
        )
        import torch, copy

        set_seed(args.seed)
        device = torch.device("cpu")
        images, tabular, labels, feat_names = generate_synthetic_data(
            n_samples=80, seed=args.seed
        )
        folds = get_stratified_folds(labels.numpy().astype(int), 2, args.seed)
        train_idx, val_idx = folds[0]

        from torch.utils.data import DataLoader
        val_ds = PCOSMultimodalDataset(images[val_idx], tabular[val_idx], labels[val_idx])
        val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

        mm = MultimodalPCOSNet(tabular.shape[1], pretrained=False).to(device)

        model_names_list = ["Multimodal (Full)", "Multimodal (No Image)"]
        a_probs: Dict[str, List[np.ndarray]] = {m: [] for m in model_names_list}
        a_labels: Dict[str, List[np.ndarray]] = {m: [] for m in model_names_list}

        mm.eval()
        with torch.no_grad():
            for batch in val_loader:
                imgs, tabs, lbls = batch
                p1 = torch.sigmoid(mm(imgs, tabs)).numpy()
                p2 = torch.sigmoid(mm(imgs, tabs, mask_image=True)).numpy()
                a_probs["Multimodal (Full)"].append(p1)
                a_labels["Multimodal (Full)"].append(lbls.numpy())
                a_probs["Multimodal (No Image)"].append(p2)
                a_labels["Multimodal (No Image)"].append(lbls.numpy())

        generate_evaluation_report(a_probs, a_labels, model_names_list, args.output_dir)
        print("✓ Standalone evaluation dry-run complete.")

