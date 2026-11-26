"""
Multimodal PCOS Network
=======================
* **ImageEncoder** – EfficientNet-B0 / MobileNetV2 → 128-d L2-normalised embedding
* **TabularEncoder** – Residual MLP → 128-d L2-normalised embedding
* **ModalityDropout** – per-sample random masking (p_img=0.3, p_tab=0.1)
* **GatedAttentionFusion** – learned gates → 256-d fused vector
* **MultimodalPCOSNet** – full end-to-end model
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V2_Weights,
    efficientnet_b0,
    mobilenet_v2,
)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    """Linear → BN → ReLU → Dropout → Linear → BN  +  skip connection."""

    def __init__(self, dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))


# ---------------------------------------------------------------------------
# Vision branch
# ---------------------------------------------------------------------------
class ImageEncoder(nn.Module):
    """Pre-trained backbone → projection → L2-normalised 128-d embedding."""

    def __init__(
        self,
        embedding_dim: int = 128,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if backbone == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = efficientnet_b0(weights=weights)
            in_feat = self.backbone.classifier[1].in_features  # 1280
            self.backbone.classifier = nn.Identity()
        elif backbone == "mobilenet_v2":
            weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = mobilenet_v2(weights=weights)
            in_feat = self.backbone.classifier[1].in_features  # 1280
            self.backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.projection = nn.Sequential(
            nn.Linear(in_feat, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projection(self.backbone(x)), p=2, dim=1)


# ---------------------------------------------------------------------------
# Tabular branch
# ---------------------------------------------------------------------------
class TabularEncoder(nn.Module):
    """Residual MLP → L2-normalised 128-d embedding."""

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.res2(self.res1(self.input_proj(x)))
        return F.normalize(self.output_proj(h), p=2, dim=1)


# ---------------------------------------------------------------------------
# Modality Dropout
# ---------------------------------------------------------------------------
class ModalityDropout(nn.Module):
    """Per-sample random zeroing of image (p=0.3) or tabular (p=0.1) embeddings.

    At least one modality is always kept so the model never receives a
    fully-zero fused vector.
    """

    def __init__(
        self,
        image_drop_prob: float = 0.3,
        tabular_drop_prob: float = 0.1,
    ) -> None:
        super().__init__()
        self.p_img = image_drop_prob
        self.p_tab = tabular_drop_prob

    def forward(
        self, img_emb: torch.Tensor, tab_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.training:
            return img_emb, tab_emb

        B = img_emb.size(0)
        dev = img_emb.device
        img_mask = (torch.rand(B, 1, device=dev) >= self.p_img).float()
        tab_mask = (torch.rand(B, 1, device=dev) >= self.p_tab).float()

        # Safety: never drop both modalities for the same sample
        both_zero = (img_mask.squeeze(1) == 0) & (tab_mask.squeeze(1) == 0)
        tab_mask[both_zero] = 1.0

        return img_emb * img_mask, tab_emb * tab_mask


# ---------------------------------------------------------------------------
# Gated Attention Fusion
# ---------------------------------------------------------------------------
class GatedAttentionFusion(nn.Module):
    """Learned attention gates per modality → 256-d fused representation."""

    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.gate_img = nn.Linear(embedding_dim * 2, embedding_dim)
        self.gate_tab = nn.Linear(embedding_dim * 2, embedding_dim)

    def forward(
        self, img_emb: torch.Tensor, tab_emb: torch.Tensor
    ) -> torch.Tensor:
        combined = torch.cat([img_emb, tab_emb], dim=1)  # [B, 256]
        g_img = torch.sigmoid(self.gate_img(combined))     # [B, 128]
        g_tab = torch.sigmoid(self.gate_tab(combined))     # [B, 128]
        return torch.cat([g_img * img_emb, g_tab * tab_emb], dim=1)  # [B, 256]


# ---------------------------------------------------------------------------
# Full multimodal model
# ---------------------------------------------------------------------------
class MultimodalPCOSNet(nn.Module):
    """Image + Tabular → Gated Fusion → Binary PCOS probability."""

    def __init__(
        self,
        tabular_input_dim: int,
        embedding_dim: int = 128,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        img_drop_prob: float = 0.3,
        tab_drop_prob: float = 0.1,
    ) -> None:
        super().__init__()
        self.image_encoder = ImageEncoder(embedding_dim, backbone, pretrained)
        self.tabular_encoder = TabularEncoder(tabular_input_dim, embedding_dim)
        self.modality_dropout = ModalityDropout(img_drop_prob, tab_drop_prob)
        self.fusion = GatedAttentionFusion(embedding_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        images: torch.Tensor,
        tabular: torch.Tensor,
        mask_image: bool = False,
    ) -> torch.Tensor:
        img_emb = self.image_encoder(images)
        tab_emb = self.tabular_encoder(tabular)

        if mask_image:
            img_emb = torch.zeros_like(img_emb)

        img_emb, tab_emb = self.modality_dropout(img_emb, tab_emb)
        fused = self.fusion(img_emb, tab_emb)
        return self.classifier(fused).squeeze(1)  # [B]

