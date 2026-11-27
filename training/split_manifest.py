"""
split_manifest.py

Splits the extraction manifest into a TRAINING manifest and a held-out
INFERENCE manifest, at the EPISODE level (all frames of an episode go to the
same side), stratified by label so both sides keep the same completed /
not-completed ratio.

The inference set is never touched by train.py -- it exists to measure how
the final model behaves on episodes it has never seen.

Usage:
    python split_manifest.py --manifest ../frames/manifest.csv \
        --inference-frac 0.2 --out-dir ../frames --seed 42

Outputs (in --out-dir):
    train_manifest.csv
    inference_manifest.csv
    split_info.json          (episode lists per side, for reproducibility)
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", default=None,
                    help="Defaults to the manifest's directory")
    ap.add_argument("--inference-frac", type=float, default=0.2,
                    help="Fraction of EPISODES held out for inference")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir) if args.out_dir else manifest_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)
    required = {"episode_index", "label", "session_tag"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Manifest is missing columns: {missing}")

    # One row per episode: group id + its label.
    df["episode_id"] = df["session_tag"].astype(str) + "_ep" + df["episode_index"].astype(str)
    episodes = df[["episode_id", "label"]].drop_duplicates("episode_id")

    train_eps, infer_eps = train_test_split(
        episodes["episode_id"],
        test_size=args.inference_frac,
        stratify=episodes["label"],
        random_state=args.seed,
    )
    train_eps, infer_eps = set(train_eps), set(infer_eps)

    train_df = df[df["episode_id"].isin(train_eps)].drop(columns=["episode_id"])
    infer_df = df[df["episode_id"].isin(infer_eps)].drop(columns=["episode_id"])

    train_path = out_dir / "train_manifest.csv"
    infer_path = out_dir / "inference_manifest.csv"
    train_df.to_csv(train_path, index=False)
    infer_df.to_csv(infer_path, index=False)

    with open(out_dir / "split_info.json", "w") as f:
        json.dump({
            "source_manifest": str(manifest_path),
            "seed": args.seed,
            "inference_frac": args.inference_frac,
            "train_episodes": sorted(train_eps),
            "inference_episodes": sorted(infer_eps),
        }, f, indent=2)

    def summary(name, d):
        g = d.groupby(["session_tag", "label"]).agg(
            episodes=("episode_index", "nunique"),
            frames=("episode_index", "count"))
        print(f"\n{name}:")
        print(g)

    summary(f"TRAIN ({len(train_eps)} episodes, {len(train_df)} frames) -> {train_path}", train_df)
    summary(f"INFERENCE ({len(infer_eps)} episodes, {len(infer_df)} frames) -> {infer_path}", infer_df)


if __name__ == "__main__":
    main()
