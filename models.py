"""Model architectures, Supervised Contrastive Loss, and Mixup utilities for GraDeCAR."""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B5_Weights,
    EfficientNet_B7_Weights,
    ResNet50_Weights,
    ResNet152_Weights,
    convnext_tiny,
    efficientnet_b5,
    efficientnet_b7,
    resnet50,
    resnet152,
)

SUPPORTED_BACKBONES = (
    "efficientnet_b5",
    "efficientnet_b7",
    "resnet152",
    "resnet50",
    "convnext_tiny",
)


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (Eq. 2 of the GraDeCAR paper)."""

    def __init__(self, temperature: float = 0.07, eps: float = 1e-6):
        super().__init__()
        self.temperature = temperature
        self.eps = eps

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        batch_size = features.shape[0]
        eye = torch.eye(batch_size, device=device)

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        mask = mask - eye  # exclude self-contrast

        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T), self.temperature
        )
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        exp_logits = torch.exp(logits) * (1.0 - eye)
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + self.eps)

        mask_sum = torch.clamp(mask.sum(dim=1), min=self.eps)
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / mask_sum

        loss = -mean_log_prob_pos
        return loss.mean()


def mixup_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply input-space Mixup (Eq. 1 of the GraDeCAR paper)."""
    if alpha <= 0.0:
        return x, y, y, 1.0

    lam = float(np.random.beta(alpha, alpha))
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index, :]
    return mixed_x, y, y[index], lam


def _build_classifier_backbone(
    backbone: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.0,
) -> Tuple[nn.Module, int]:
    """Create a torchvision classification model and return (model, feature_dim)."""
    name = backbone.lower()
    if name == "efficientnet_b5":
        weights = EfficientNet_B5_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b5(weights=weights)
        in_features = model.classifier[1].in_features
        layers = [nn.Dropout(p=dropout), nn.Linear(in_features, num_classes)] if dropout > 0 else [nn.Linear(in_features, num_classes)]
        model.classifier = nn.Sequential(*layers)
        return model, in_features

    if name == "efficientnet_b7":
        weights = EfficientNet_B7_Weights.IMAGENET1K_V1 if pretrained else None
        model = efficientnet_b7(weights=weights)
        in_features = model.classifier[1].in_features
        layers = [nn.Dropout(p=dropout), nn.Linear(in_features, num_classes)] if dropout > 0 else [nn.Linear(in_features, num_classes)]
        model.classifier = nn.Sequential(*layers)
        return model, in_features

    if name == "resnet152":
        weights = ResNet152_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet152(weights=weights)
        in_features = model.fc.in_features
        model.fc = (
            nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
            if dropout > 0
            else nn.Linear(in_features, num_classes)
        )
        return model, in_features

    if name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = (
            nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
            if dropout > 0
            else nn.Linear(in_features, num_classes)
        )
        return model, in_features

    if name == "convnext_tiny":
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = (
            nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
            if dropout > 0
            else nn.Linear(in_features, num_classes)
        )
        return model, in_features

    raise ValueError(
        f"Unsupported backbone '{backbone}'. Choose from: {SUPPORTED_BACKBONES}"
    )


class ContrastiveWrapper(nn.Module):
    """Wraps a backbone encoder with a linear classifier head for contrastive training.

    Preserves the exact feature-normalization behavior of the original reference
    implementation: `encoder(x)` exposes backbone representations directly while
    `forward(x)` returns L2-normalized features.
    """

    def __init__(self, encoder: nn.Module, num_classes: int, feature_dim: Optional[int] = None):
        super().__init__()
        self.encoder = encoder

        if feature_dim is not None:
            self.feature_dim = feature_dim
        elif hasattr(encoder, "classifier"):
            if isinstance(encoder.classifier, nn.Sequential):
                linear_layers = [m for m in encoder.classifier if isinstance(m, nn.Linear)]
                self.feature_dim = linear_layers[-1].in_features
            else:
                self.feature_dim = encoder.classifier.in_features
        elif hasattr(encoder, "fc"):
            if isinstance(encoder.fc, nn.Sequential):
                linear_layers = [m for m in encoder.fc if isinstance(m, nn.Linear)]
                self.feature_dim = linear_layers[-1].in_features
            else:
                self.feature_dim = encoder.fc.in_features
        else:
            raise ValueError("Unable to infer feature_dim from encoder.")

        if hasattr(encoder, "classifier"):
            if isinstance(encoder.classifier, nn.Sequential) and len(encoder.classifier) == 3:
                # ConvNeXt keeps LayerNorm2d + Flatten before the final Linear layer
                encoder.classifier[2] = nn.Identity()
            else:
                encoder.classifier = nn.Identity()
        elif hasattr(encoder, "fc"):
            encoder.fc = nn.Identity()

        self.linear = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder(x), dim=1)


def get_cleanlab_model(
    num_classes: int,
    backbone: str = "efficientnet_b5",
    pretrained: bool = True,
    dropout: float = 0.4,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Build the initialization backbone used during K-fold CleanLab filtering."""
    model, _ = _build_classifier_backbone(
        backbone=backbone, num_classes=num_classes, pretrained=pretrained, dropout=dropout
    )
    return model.to(device) if device is not None else model


def get_cnn_model(
    num_classes: int,
    backbone: str = "resnet152",
    pretrained: bool = True,
    dropout: float = 0.0,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Build the discriminative CNN classifier branch."""
    model, _ = _build_classifier_backbone(
        backbone=backbone, num_classes=num_classes, pretrained=pretrained, dropout=dropout
    )
    return model.to(device) if device is not None else model


def get_contrastive_model(
    num_classes: int,
    backbone: str = "efficientnet_b5",
    pretrained: bool = True,
    device: Optional[torch.device] = None,
) -> ContrastiveWrapper:
    """Build the contrastive branch wrapped in ContrastiveWrapper."""
    base_model, feature_dim = _build_classifier_backbone(
        backbone=backbone, num_classes=num_classes, pretrained=pretrained, dropout=0.0
    )
    model = ContrastiveWrapper(base_model, num_classes=num_classes, feature_dim=feature_dim)
    return model.to(device) if device is not None else model
