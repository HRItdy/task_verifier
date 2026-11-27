"""
model.py

Dual-view binary classifier: a shared CNN backbone (pretrained on ImageNet)
encodes each camera view separately, embeddings are concatenated, and an MLP
head predicts a single completion logit.

Shared weights between the two views keeps the parameter count small and
works well when both cameras look at a similar scene from different angles.
"""

import torch
import torch.nn as nn
from torchvision import models


class TwoViewClassifier(nn.Module):
    """Multi-view classifier. Despite the historical name, `n_views` sets how
    many camera views are fused (n_views=1 -> single camera, e.g. wrist only).
    Default 2 keeps old checkpoints loadable."""

    def __init__(self, backbone_name="resnet18", pretrained=True, freeze_backbone_epochs=0,
                 n_views=2):
        super().__init__()
        self.n_views = n_views
        if backbone_name == "resnet18":
            backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            embed_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif backbone_name == "mobilenet_v3_small":
            backbone = models.mobilenet_v3_small(
                weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            )
            embed_dim = backbone.classifier[0].in_features
            backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone {backbone_name}")

        self.backbone = backbone  # shared across both views
        self.embed_dim = embed_dim
        self.freeze_backbone_epochs = freeze_backbone_epochs

        self.head = nn.Sequential(
            nn.Linear(embed_dim * n_views, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def set_backbone_frozen(self, frozen: bool):
        for p in self.backbone.parameters():
            p.requires_grad = not frozen

    def forward(self, *views):
        assert len(views) == self.n_views, f"expected {self.n_views} views, got {len(views)}"
        fused = torch.cat([self.backbone(v) for v in views], dim=1)
        logit = self.head(fused).squeeze(-1)
        return logit


MultiViewClassifier = TwoViewClassifier
