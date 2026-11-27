"""
gradcam.py

Grad-CAM for the (single- or multi-view) completion verifier. Hooks the last
ResNet conv block (backbone.layer4) and explains the completion logit.

Usage:
    python gradcam.py --checkpoint checkpoints_ur10_wrist/best_model.pt \
        --manifest frames_ur10_wrist/inference_manifest.csv \
        --out checkpoints_ur10_wrist/gradcam

Outputs (in --out):
    <session>/<frame>_cam.png   per-frame overlay (image | heatmap overlay)
    sheet.png                   contact sheet, one row per session
    mean_cam_per_session.png    average heatmap per session (where it looks on average)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image, ImageDraw

from dataset import build_transforms
from model import TwoViewClassifier


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out

    def __call__(self, views, sign=1.0):
        """Returns (prob, [cam per view]) for a single sample. Explains the
        completion logit (positive = evidence for 'completed')."""
        self.model.zero_grad()
        acts, feats = [], []
        # run each view through the backbone separately so each gets its own CAM
        for v in views:
            feats.append(self.model.backbone(v))
            acts.append(self.acts)
        logit = self.model.head(torch.cat(feats, dim=1)).squeeze()
        for a in acts:
            a.retain_grad()
        (sign * logit).backward()  # sign=-1 explains 'not completed'
        cams = []
        for a in acts:
            g = a.grad  # (1, C, h, w)
            w = g.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * a).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=views[0].shape[-2:], mode="bilinear",
                                align_corners=False)[0, 0]
            cam = cam / (cam.max() + 1e-8)
            cams.append(cam.detach().cpu().numpy())
        return torch.sigmoid(logit).item(), cams


def overlay(img: Image.Image, cam: np.ndarray, alpha=0.45):
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    heat = colormaps["jet"](np.asarray(cam_img) / 255.0)[..., :3]
    base = np.asarray(img).astype(np.float32) / 255.0
    return Image.fromarray(((1 - alpha) * base + alpha * heat).clip(0, 1).__mul__(255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--target", choices=["completed", "not_completed"], default="completed",
                    help="Which class's evidence to visualise")
    ap.add_argument("--per-row", type=int, default=6, help="frames per session in sheet.png")
    args = ap.parse_args()

    cfg_path = Path(args.checkpoint).with_name("train_config.json")
    cfg = json.load(open(cfg_path)) if cfg_path.exists() else {}
    n_views = cfg.get("n_views", 2)
    backbone = cfg.get("backbone", "resnet18")
    assert backbone == "resnet18", "gradcam.py hooks backbone.layer4 (resnet18 only)"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TwoViewClassifier(backbone_name=backbone, pretrained=False, n_views=n_views)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device).eval()
    gc = GradCAM(model, model.backbone.layer4)
    tfm = build_transforms(args.image_size, train=False)

    df = pd.read_csv(args.manifest)
    cam_cols = cfg.get("cam_cols") or sorted(c for c in df.columns if c.startswith("path_"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tiles, mean_cams = {}, {}
    for _, row in df.iterrows():
        imgs = [Image.open(row[c]).convert("RGB") for c in cam_cols]
        views = [tfm(im).unsqueeze(0).to(device) for im in imgs]
        prob, cams = gc(views, sign=1.0 if args.target == "completed" else -1.0)
        tag = row["session_tag"]
        short = tag.split("_")[-1]
        mean_cams.setdefault(tag, []).append(cams[0])

        panels = []
        for im, cam in zip(imgs, cams):
            panels += [im, overlay(im, cam)]
        W, H = panels[0].size
        canvas = Image.new("RGB", (W * len(panels), H + 30), "white")
        for i, p in enumerate(panels):
            canvas.paste(p, (i * W, 30))
        ImageDraw.Draw(canvas).text(
            (8, 8), f"{short} ep{row['episode_index']}  label={row['label']}  "
                    f"P(completed)={prob:.3f}", fill="black")
        d = out / tag
        d.mkdir(exist_ok=True)
        canvas.save(d / f"ep{int(row['episode_index']):04d}_cam.png")
        tiles.setdefault(tag, []).append((overlay(imgs[0], cams[0]), prob, row["episode_index"]))

    # contact sheet: one row per session, view 0 overlays
    TW, TH = 320, 240
    sessions = sorted(tiles)
    sheet = Image.new("RGB", (TW * args.per_row, (TH + 18) * len(sessions)), "white")
    dr = ImageDraw.Draw(sheet)
    for r, tag in enumerate(sessions):
        for c, (im, prob, ep) in enumerate(tiles[tag][:args.per_row]):
            y = r * (TH + 18)
            sheet.paste(im.resize((TW, TH)), (c * TW, y + 18))
            dr.text((c * TW + 4, y + 3), f"{tag.split('_')[-1]} ep{ep} p={prob:.2f}", fill="black")
    sheet.save(out / "sheet.png")

    # mean CAM per session
    ref = Image.open(df[cam_cols[0]].iloc[0]).convert("RGB")
    mc = Image.new("RGB", (TW * len(sessions), TH + 18), "white")
    dr = ImageDraw.Draw(mc)
    for i, tag in enumerate(sessions):
        m = np.mean(mean_cams[tag], axis=0)
        m = m / (m.max() + 1e-8)
        heat = Image.fromarray((colormaps["jet"](m)[..., :3] * 255).astype(np.uint8))
        mc.paste(heat.resize((TW, TH)), (i * TW, 18))
        dr.text((i * TW + 4, 3), f"mean CAM {tag.split('_')[-1]} (n={len(mean_cams[tag])})",
                fill="black")
    mc.save(out / "mean_cam_per_session.png")
    print(f"Wrote {len(df)} overlays, sheet.png and mean_cam_per_session.png to {out}")


if __name__ == "__main__":
    main()
