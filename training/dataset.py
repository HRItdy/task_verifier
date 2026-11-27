"""
dataset.py

Torch Dataset that reads the manifest CSV produced by extract_frames.py and
returns (img_cam1, img_cam2, label, episode_index, session_tag) tuples.

Handles an arbitrary number of camera path_* columns, but is written assuming
exactly two (as requested). If your manifest has more/fewer camera columns,
adjust `CAM_COLS` detection below.
"""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size=224, train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.0),  # keep off by default: flipping may invert
                                                       # left/right task semantics; enable if safe.
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class TwoViewFrameDataset(Dataset):
    def __init__(self, manifest_csv, cam_cols=None, image_size=224, train=True, n_views=None):
        self.df = pd.read_csv(manifest_csv)
        if cam_cols is None:
            cam_cols = sorted([c for c in self.df.columns if c.startswith("path_")])
        if n_views is not None:
            assert len(cam_cols) == n_views, (
                f"Expected {n_views} camera column(s), found {cam_cols}. "
                "Pass cam_cols explicitly if your manifest differs."
            )
        assert len(cam_cols) >= 1, "No path_* camera columns in manifest."
        self.cam_cols = cam_cols
        self.transform = build_transforms(image_size, train=train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        views = [self.transform(Image.open(row[c]).convert("RGB")) for c in self.cam_cols]
        label = torch.tensor(float(row["label"]))
        out = {
            "views": views,  # list of tensors, one per camera (collated to list of batches)
            "label": label,
            "episode_index": int(row["episode_index"]),
            "session_tag": row["session_tag"],
        }
        for i, v in enumerate(views[:2], start=1):  # backward-compat keys
            out[f"img{i}"] = v
        return out
