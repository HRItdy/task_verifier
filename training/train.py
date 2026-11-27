"""
train.py

Trains the TwoViewClassifier on train_manifest.csv (produced by
split_manifest.py). Internally carves an episode-grouped validation subset out
of the training manifest for checkpoint selection; the inference manifest is
NEVER read here -- evaluate it afterwards with evaluate.py.

Usage:
    python train.py --train-manifest ../frames/train_manifest.csv \
        --epochs 20 --out ../checkpoints
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Subset

from dataset import TwoViewFrameDataset
from model import TwoViewClassifier


def grouped_split(df, val_frac=0.15, seed=42):
    groups = df["session_tag"].astype(str) + "_" + df["episode_index"].astype(str)
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(gss.split(df, groups=groups, y=df["label"]))
    return train_idx, val_idx


def run_epoch(model, loader, device, optimizer=None, pos_weight=None):
    train_mode = optimizer is not None
    model.train(train_mode)
    pw = None if pos_weight is None else torch.tensor(pos_weight, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

    total_loss, all_preds, all_labels, all_sessions = 0.0, [], [], []
    ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with ctx:
        for batch in loader:
            views = [v.to(device) for v in batch["views"]]
            labels = batch["label"].to(device)

            logits = model(*views)
            loss = criterion(logits, labels)

            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            all_preds += (torch.sigmoid(logits) > 0.5).long().cpu().tolist()
            all_labels += labels.long().cpu().tolist()
            all_sessions += list(batch["session_tag"])

    avg_loss = total_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    return avg_loss, acc, f1, all_preds, all_labels, all_sessions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", required=True,
                    help="train_manifest.csv from split_manifest.py")
    ap.add_argument("--out", default="./checkpoints")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--backbone", default="resnet18",
                    choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--freeze-epochs", type=int, default=2,
                    help="Epochs with the pretrained backbone frozen before fine-tuning")
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="Fraction of TRAINING episodes used for validation/"
                         "checkpoint selection (separate from the inference set)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pos-weight", default="auto",
                    help="BCE pos_weight for label 1: 'auto' = n_neg/n_pos on the train "
                         "subset (handles class imbalance), 'none', or a number")
    ap.add_argument("--cam-cols", nargs="*", default=None,
                    help="Manifest path_* columns to use as views (default: all)")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="Skip ImageNet weight download (offline testing; "
                         "expect worse results on real data)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    full_train_ds = TwoViewFrameDataset(args.train_manifest, cam_cols=args.cam_cols,
                                        image_size=args.image_size, train=True)
    full_val_ds = TwoViewFrameDataset(args.train_manifest, cam_cols=full_train_ds.cam_cols,
                                      image_size=args.image_size, train=False)
    n_views = len(full_train_ds.cam_cols)
    args.cam_cols = full_train_ds.cam_cols
    args.n_views = n_views
    print(f"Views ({n_views}): {full_train_ds.cam_cols}")

    train_idx, val_idx = grouped_split(full_train_ds.df, val_frac=args.val_frac, seed=args.seed)
    train_ds = Subset(full_train_ds, train_idx)
    val_ds = Subset(full_val_ds, val_idx)
    print(f"Train frames: {len(train_ds)} | Val frames: {len(val_ds)} "
          f"(episode-grouped, both drawn from the training manifest)")

    tr_labels = full_train_ds.df["label"].iloc[train_idx]
    n_pos, n_neg = int((tr_labels == 1).sum()), int((tr_labels == 0).sum())
    if str(args.pos_weight).lower() == "auto":
        pos_weight = n_neg / max(n_pos, 1)
    elif str(args.pos_weight).lower() == "none":
        pos_weight = None
    else:
        pos_weight = float(args.pos_weight)
    args.pos_weight_value = pos_weight
    print(f"Train label counts: pos={n_pos} neg={n_neg} -> pos_weight={pos_weight}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    model = TwoViewClassifier(backbone_name=args.backbone,
                              pretrained=not args.no_pretrained, n_views=n_views).to(device)
    model.set_backbone_frozen(args.freeze_epochs > 0)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1, best_val_loss = -1.0, float("inf")

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            print("Unfreezing backbone for fine-tuning.")
            model.set_backbone_frozen(False)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr / 5)

        train_loss, train_acc, train_f1, *_ = run_epoch(model, train_loader, device, optimizer, pos_weight)
        val_loss, val_acc, val_f1, *_ = run_epoch(model, val_loader, device, None, pos_weight)

        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
              f"| val_loss={val_loss:.4f} val_acc={val_acc:.3f} val_f1={val_f1:.3f}")

        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1, best_val_loss = val_f1, val_loss
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            with open(out_dir / "train_config.json", "w") as f:
                json.dump(vars(args), f, indent=2)
            print(f"  -> saved new best checkpoint (val_f1={val_f1:.3f})")

    # Final report on the internal validation split with the best checkpoint.
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    _, val_acc, val_f1, preds, labels, sessions = run_epoch(model, val_loader, device, None)
    print("\nBest checkpoint -- internal val confusion matrix "
          "[rows=true 0/1, cols=pred 0/1]:\n", confusion_matrix(labels, preds))
    diag = pd.DataFrame({"pred": preds, "label": labels, "session": sessions})
    print("\nPer-session val accuracy:")
    print(diag.groupby("session").apply(lambda d: (d["pred"] == d["label"]).mean()))
    print("\nNow evaluate the held-out set:  "
          "python evaluate.py --checkpoint", out_dir / "best_model.pt",
          "--manifest ../frames/inference_manifest.csv")


if __name__ == "__main__":
    main()
