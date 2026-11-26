"""
Explainability
==============
* **Grad-CAM** – class-activation heatmaps overlaid on ultrasound scans
* **SHAP** – summary and force plots for clinical / tabular features
"""

import os
import sys
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
class GradCAM:
    """Gradient-weighted Class Activation Mapping for the image branch."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        target_layer.register_forward_hook(self._fwd_hook)
        # Use full backward hook (PyTorch ≥ 1.10) with graceful fallback
        try:
            target_layer.register_full_backward_hook(self._bwd_hook)
        except AttributeError:
            target_layer.register_backward_hook(self._bwd_hook)  # type: ignore[arg-type]

    def _fwd_hook(self, module: nn.Module, inp, out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _bwd_hook(self, module: nn.Module, grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    @torch.enable_grad()
    def generate(
        self,
        image: torch.Tensor,
        tabular: torch.Tensor,
        target_size: tuple = (224, 224),
    ) -> np.ndarray:
        """Return normalised heatmap ``[H, W]`` in ``[0, 1]``."""
        self.model.eval()
        image = image.clone().requires_grad_(True)

        logit = self.model(image, tabular)
        self.model.zero_grad()
        logit.sum().backward()

        assert self.gradients is not None and self.activations is not None
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=target_size, mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        return (cam - cam_min) / (cam_max - cam_min + 1e-8)


# ---------------------------------------------------------------------------
# Grad-CAM heatmap generation
# ---------------------------------------------------------------------------
def generate_gradcam_heatmaps(
    model: nn.Module,
    dataset,  # PCOSMultimodalDataset
    device: torch.device,
    output_dir: str,
    n_samples: int = 4,
) -> None:
    """Save Grad-CAM overlay PNGs for *n_samples* validation images."""
    save_dir = os.path.join(output_dir, "gradcam")
    os.makedirs(save_dir, exist_ok=True)

    target_layer = model.image_encoder.backbone.features[-1]
    gc = GradCAM(model, target_layer)
    model.to(device)

    n = min(n_samples, len(dataset))
    for i in range(n):
        img, tab, label = dataset[i]
        img_t = img.unsqueeze(0).to(device)
        tab_t = tab.unsqueeze(0).to(device)

        heatmap = gc.generate(img_t, tab_t)

        # Normalise image for display
        img_np = img.permute(1, 2, 0).numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].imshow(img_np)
        axes[0].set_title("Ultrasound Image", fontsize=11)
        axes[0].axis("off")

        axes[1].imshow(heatmap, cmap="jet")
        axes[1].set_title("Grad-CAM Heatmap", fontsize=11)
        axes[1].axis("off")

        axes[2].imshow(img_np)
        axes[2].imshow(heatmap, cmap="jet", alpha=0.45)
        lbl = "PCOS" if label.item() > 0.5 else "Non-PCOS"
        axes[2].set_title(f"Overlay  (GT: {lbl})", fontsize=11)
        axes[2].axis("off")

        fig.tight_layout()
        fig.savefig(
            os.path.join(save_dir, f"gradcam_sample_{i}.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    print(f"  ✓ Grad-CAM heatmaps ({n} samples) → {save_dir}")


# ---------------------------------------------------------------------------
# SHAP explanations
# ---------------------------------------------------------------------------
def generate_shap_explanations(
    model: nn.Module,
    tabular: torch.Tensor,
    labels: torch.Tensor,
    feature_names: List[str],
    device: torch.device,
    output_dir: str,
    n_background: int = 20,
    n_explain: int = 10,
) -> None:
    """Generate SHAP summary and force plots for the clinical features."""
    import shap  # lazy import – expensive

    save_dir = os.path.join(output_dir, "shap")
    os.makedirs(save_dir, exist_ok=True)

    model.eval()
    model.to(device)

    # Prediction wrapper: image branch masked → explains tabular only
    def predict_fn(tab_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tab_t = torch.tensor(tab_np, dtype=torch.float32).to(device)
            dummy = torch.zeros(tab_t.size(0), 3, 224, 224, device=device)
            logits = model(dummy, tab_t, mask_image=True)
            return torch.sigmoid(logits).cpu().numpy()

    background = tabular[:n_background].numpy()
    explain = tabular[:n_explain].numpy()

    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(explain, nsamples=50, silent=True)

    # Summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, explain, feature_names=feature_names, show=False)
    plt.title("SHAP Feature Importance (Tabular Branch)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(
        os.path.join(save_dir, "shap_summary.png"), dpi=300, bbox_inches="tight"
    )
    plt.close("all")

    # Force plot (first sample)
    try:
        shap.force_plot(
            explainer.expected_value,
            shap_values[0],
            explain[0],
            feature_names=feature_names,
            matplotlib=True,
            show=False,
        )
        plt.savefig(
            os.path.join(save_dir, "shap_force_sample_0.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close("all")
    except Exception:
        pass  # force_plot can fail in headless environments

    print(f"  ✓ SHAP explanations → {save_dir}")

