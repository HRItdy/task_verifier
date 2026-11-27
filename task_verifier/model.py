"""Network definition used by the verifier checkpoint.

Must stay identical to keyevent/model.py (TwoViewClassifier): a shared
ResNet18/MobileNetV3 backbone per camera view, embeddings concatenated, MLP
head -> one "completed" logit. Pretrained weights are never downloaded here;
everything comes from the checkpoint.
"""

import torch
import torch.nn as nn
from torchvision import models


class CompletionClassifier(nn.Module):
    def __init__(self, backbone_name="resnet18", n_views=1):
        super().__init__()
        if backbone_name == "resnet18":
            backbone = models.resnet18(weights=None)
            embed_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif backbone_name == "mobilenet_v3_small":
            backbone = models.mobilenet_v3_small(weights=None)
            embed_dim = backbone.classifier[0].in_features
            backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone {backbone_name}")
        self.backbone = backbone
        self.n_views = n_views
        self.head = nn.Sequential(
            nn.Linear(embed_dim * n_views, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, *views):
        assert len(views) == self.n_views, f"expected {self.n_views} views, got {len(views)}"
        fused = torch.cat([self.backbone(v) for v in views], dim=1)
        return self.head(fused).squeeze(-1)
