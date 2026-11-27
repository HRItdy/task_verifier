"""
infer.py

Run the trained completion-verifier on a new pair of camera images.

Usage:
    python infer.py --checkpoint ./checkpoints/best_model.pt \
        --img1 path/to/camera_1_frame.png --img2 path/to/camera_2_frame.png
    # single-view checkpoint (e.g. wrist only):
    python infer.py --checkpoint ./checkpoints_ur10_wrist/best_model.pt --img1 wrist.png
"""

import argparse

import torch
from PIL import Image

from dataset import build_transforms
from model import TwoViewClassifier


def load_train_config(checkpoint_path):
    import json
    from pathlib import Path
    cfg_path = Path(checkpoint_path).with_name("train_config.json")
    return json.load(open(cfg_path)) if cfg_path.exists() else {}


def load_model(checkpoint_path, backbone="resnet18", device="cpu"):
    n_views = load_train_config(checkpoint_path).get("n_views", 2)
    model = TwoViewClassifier(backbone_name=backbone, pretrained=False, n_views=n_views)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict(model, img1_path, img2_path=None, image_size=224, device="cpu"):
    tfm = build_transforms(image_size, train=False)
    paths = [p for p in (img1_path, img2_path) if p is not None][:model.n_views]
    assert len(paths) == model.n_views, f"model expects {model.n_views} image(s)"
    views = [tfm(Image.open(p).convert("RGB")).unsqueeze(0).to(device) for p in paths]
    with torch.no_grad():
        logit = model(*views)
        prob_completed = torch.sigmoid(logit).item()
    return prob_completed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--img1", required=True)
    ap.add_argument("--img2", default=None, help="Second view (two-view checkpoints only)")
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--image-size", type=int, default=224)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, backbone=args.backbone, device=device)
    prob = predict(model, args.img1, args.img2, image_size=args.image_size, device=device)

    label = "COMPLETED" if prob > 0.5 else "NOT COMPLETED"
    print(f"P(completed) = {prob:.3f}  ->  {label}")


if __name__ == "__main__":
    main()
