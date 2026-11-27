"""
evaluate.py

Runs the trained checkpoint on the held-out inference manifest and reports
frame-level and episode-level metrics. Episode-level prediction = majority
vote (mean probability > 0.5) over that episode's frames, which is usually
what you actually deploy.

Usage:
    python evaluate.py --checkpoint ../checkpoints/best_model.pt \
        --manifest ../frames/inference_manifest.csv \
        --out ../checkpoints/inference_predictions.csv
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from dataset import TwoViewFrameDataset
from model import TwoViewClassifier


def load_train_config(checkpoint_path):
    import json
    from pathlib import Path
    cfg_path = Path(checkpoint_path).with_name("train_config.json")
    return json.load(open(cfg_path)) if cfg_path.exists() else {}


@torch.no_grad()
def collect_probs(model, loader, device):
    model.eval()
    probs, labels, eps, sessions = [], [], [], []
    for batch in loader:
        logits = model(*[v.to(device) for v in batch["views"]])
        probs += torch.sigmoid(logits).cpu().tolist()
        labels += batch["label"].long().tolist()
        eps += [int(e) for e in batch["episode_index"]]
        sessions += list(batch["session_tag"])
    return probs, labels, eps, sessions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True,
                    help="inference_manifest.csv from split_manifest.py")
    ap.add_argument("--backbone", default="resnet18",
                    choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="inference_predictions.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_train_config(args.checkpoint)
    cam_cols = cfg.get("cam_cols")  # None for old checkpoints -> all path_* columns
    n_views = cfg.get("n_views", 2)
    model = TwoViewClassifier(backbone_name=args.backbone, pretrained=False, n_views=n_views)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)

    ds = TwoViewFrameDataset(args.manifest, cam_cols=cam_cols, image_size=args.image_size,
                             train=False, n_views=n_views)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    probs, labels, eps, sessions = collect_probs(model, loader, device)
    preds = [int(p > 0.5) for p in probs]

    print(f"\n=== FRAME-LEVEL ({len(labels)} frames) ===")
    print(f"accuracy: {accuracy_score(labels, preds):.3f}")
    print(f"f1:       {f1_score(labels, preds, zero_division=0):.3f}")
    try:
        print(f"roc-auc:  {roc_auc_score(labels, probs):.3f}")
    except ValueError:
        pass
    print("confusion matrix [rows=true 0/1, cols=pred 0/1]:\n",
          confusion_matrix(labels, preds))

    df = pd.DataFrame({"session_tag": sessions, "episode_index": eps,
                       "label": labels, "prob_completed": probs, "pred": preds})

    # Episode-level: average frame probabilities per episode, threshold at 0.5.
    ep = (df.groupby(["session_tag", "episode_index"])
            .agg(label=("label", "first"), mean_prob=("prob_completed", "mean"))
            .reset_index())
    ep["pred"] = (ep["mean_prob"] > 0.5).astype(int)
    print(f"\n=== EPISODE-LEVEL ({len(ep)} episodes, mean-prob vote) ===")
    print(f"accuracy: {accuracy_score(ep['label'], ep['pred']):.3f}")
    print(f"f1:       {f1_score(ep['label'], ep['pred'], zero_division=0):.3f}")
    print("confusion matrix:\n", confusion_matrix(ep["label"], ep["pred"]))

    print("\nPer-session frame accuracy:")
    print(df.groupby("session_tag").apply(lambda d: (d["pred"] == d["label"]).mean()))

    misclassified = ep[ep["pred"] != ep["label"]]
    if len(misclassified):
        print("\nMisclassified episodes (inspect these frames):")
        print(misclassified.to_string(index=False))

    out_path = Path(args.out)
    df.to_csv(out_path, index=False)
    ep.to_csv(out_path.with_name(out_path.stem + "_episode_level.csv"), index=False)
    print(f"\nWrote {out_path} and {out_path.with_name(out_path.stem + '_episode_level.csv')}")


if __name__ == "__main__":
    main()
