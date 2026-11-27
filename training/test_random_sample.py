"""
test_random_sample.py

Randomly samples frame pairs from the inference manifest and runs the trained
verifier on them, printing prediction vs ground truth per sample.

Each manifest row is one frame pair (camera_1 + camera_2 of the same moment),
which is exactly what the model takes as one input.

Usage:
    python test_random_sample.py --checkpoint ../checkpoints/best_model.pt \
        --manifest ../frames/inference_manifest.csv --n 5

    # reproducible pick:
    python test_random_sample.py ... --seed 7

    # print the equivalent infer.py command for each sample too:
    python test_random_sample.py ... --show-commands
"""

import argparse

import pandas as pd
import torch
from PIL import Image

from dataset import build_transforms
from model import TwoViewClassifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True,
                    help="inference_manifest.csv (or any manifest)")
    ap.add_argument("--n", type=int, default=3, help="Number of random frame pairs")
    ap.add_argument("--seed", type=int, default=None,
                    help="Set for a reproducible sample; omit for a fresh random pick")
    ap.add_argument("--backbone", default="resnet18",
                    choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--show-commands", action="store_true",
                    help="Also print the equivalent infer.py command per sample")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoViewClassifier(backbone_name=args.backbone, pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device).eval()
    tfm = build_transforms(args.image_size, train=False)

    df = pd.read_csv(args.manifest)
    cam_cols = sorted(c for c in df.columns if c.startswith("path_"))
    assert len(cam_cols) == 2, f"Expected 2 camera columns, found {cam_cols}"

    sample = df.sample(n=min(args.n, len(df)), random_state=args.seed)

    correct = 0
    for i, (_, row) in enumerate(sample.iterrows(), 1):
        t1 = tfm(Image.open(row[cam_cols[0]]).convert("RGB")).unsqueeze(0).to(device)
        t2 = tfm(Image.open(row[cam_cols[1]]).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            prob = torch.sigmoid(model(t1, t2)).item()
        pred = int(prob > 0.5)
        true = int(row["label"])
        ok = pred == true
        correct += ok

        print(f"\n[{i}/{len(sample)}] episode {int(row['episode_index'])} "
              f"of {row['session_tag']}")
        print(f"  cam1: {row[cam_cols[0]]}")
        print(f"  cam2: {row[cam_cols[1]]}")
        print(f"  true label:  {true} ({'completed' if true else 'not completed'})")
        print(f"  P(completed) = {prob:.3f} -> pred {pred} "
              f"({'completed' if pred else 'not completed'})  "
              f"{'CORRECT' if ok else 'WRONG'}")
        if args.show_commands:
            print(f"  reproduce: python infer.py --checkpoint {args.checkpoint} "
                  f"--img1 {row[cam_cols[0]]} --img2 {row[cam_cols[1]]}")

    print(f"\n{correct}/{len(sample)} correct on this random sample.")


if __name__ == "__main__":
    main()
