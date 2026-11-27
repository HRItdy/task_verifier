"""
extract_frames.py  (v2)

Downloads two LeRobot datasets and extracts N frames per episode (first or
last, per --position) from every camera view, saving PNGs plus a manifest CSV.

Label convention:
    label 0 -> "not completed"  (dataset A)
    label 1 -> "completed"      (dataset B)

Usage:
    python extract_frames.py \
        --not-completed-repo ases200q2/UR5_RTDE_SpaceMouse_EE_v3_20260625-135224_filtered \
        --completed-repo ases200q2/UR5_RTDE_SpaceMouse_EE_pick_and_place_object_Easy_filtered \
        --n-frames 5 --position first \
        --out-dir ./frames

    # Recommended for a TRUE completion verifier:
    #   --position last
    # (first frames of a "completed" episode show the scene BEFORE completion,
    #  so any learned signal is session fingerprinting, not task state.)

Auth: run `huggingface-cli login` first, or pass --hf-token, if the
"not completed" repo is private to your account.

Written defensively across lerobot versions (the dataset API changed between
v2.x and v3.0). Run with --inspect-only first to confirm feature keys.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm


# --------------------------------------------------------------------------
# lerobot import shim: the LeRobotDataset class moved between releases.
# --------------------------------------------------------------------------
def import_lerobot_dataset():
    candidates = [
        "lerobot.datasets.lerobot_dataset",          # lerobot >= 0.3 (v3.0 format era)
        "lerobot.common.datasets.lerobot_dataset",   # older releases
    ]
    last_err = None
    for mod_path in candidates:
        try:
            mod = __import__(mod_path, fromlist=["LeRobotDataset"])
            return mod.LeRobotDataset
        except (ImportError, AttributeError) as e:
            last_err = e
    raise ImportError(
        "Could not import LeRobotDataset from any known location. "
        f"Installed lerobot version may be incompatible. Last error: {last_err}\n"
        "Try: pip install -U lerobot"
    )


def to_pil(img):
    """Normalize tensor (CHW float 0-1 / HWC uint8), ndarray, or PIL -> PIL."""
    if isinstance(img, Image.Image):
        return img
    import numpy as np
    try:
        import torch
        if isinstance(img, torch.Tensor):
            img = img.detach().cpu().numpy()
    except ImportError:
        pass
    if isinstance(img, np.ndarray):
        arr = img
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[0] < arr.shape[-1]:
            arr = arr.transpose(1, 2, 0)  # CHW -> HWC
        if arr.dtype != np.uint8:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        return Image.fromarray(arr)
    raise TypeError(f"Cannot convert image of type {type(img)}")


def discover_camera_keys(dataset):
    """Find observation-image feature keys across lerobot versions."""
    # Newer versions expose meta.camera_keys; some expose dataset.camera_keys.
    for holder in (getattr(dataset, "meta", None), dataset):
        keys = getattr(holder, "camera_keys", None)
        if keys:
            return list(keys)
    # Fallback: scan the features spec.
    info = getattr(getattr(dataset, "meta", None), "info", None) or {}
    feats = info.get("features", {})
    cam_keys = [
        k for k, v in feats.items()
        if isinstance(v, dict) and v.get("dtype") in ("image", "video")
    ]
    if not cam_keys:
        raise RuntimeError(
            "Could not auto-detect camera keys; inspect dataset features manually "
            "(run with --inspect-only) and pass --camera-keys."
        )
    return cam_keys


def episode_index_ranges(dataset):
    """{episode_index: (start_global_idx, end_global_idx_exclusive)} across versions."""
    # Path 1: episode_data_index attribute (dict of tensors "from"/"to")
    edi = getattr(dataset, "episode_data_index", None)
    if edi is not None:
        try:
            starts = edi["from"].tolist()
            ends = edi["to"].tolist()
            return {i: (int(s), int(e)) for i, (s, e) in enumerate(zip(starts, ends))}
        except Exception:
            pass
    # Path 2: meta.episodes table with per-episode lengths
    meta = getattr(dataset, "meta", None)
    episodes = getattr(meta, "episodes", None)
    if episodes is not None:
        try:
            # episodes may be a dict-of-lists, a list-of-dicts, or a dataframe-like
            if hasattr(episodes, "__getitem__") and "length" in episodes:
                lengths = list(episodes["length"])
            else:
                lengths = [int(ep["length"]) for ep in episodes]
            ranges, cursor = {}, 0
            for i, L in enumerate(lengths):
                ranges[i] = (cursor, cursor + int(L))
                cursor += int(L)
            return ranges
        except Exception:
            pass
    # Path 3: brute force -- scan episode_index column sample by sample (slow but safe)
    print("WARNING: falling back to brute-force episode boundary scan (slow).")
    ranges = {}
    current_ep, start = None, 0
    n = len(dataset)
    for idx in range(n):
        ep = int(dataset[idx]["episode_index"])
        if ep != current_ep:
            if current_ep is not None:
                ranges[current_ep] = (start, idx)
            current_ep, start = ep, idx
    if current_ep is not None:
        ranges[current_ep] = (start, n)
    return ranges


def extract_from_repo(repo_id, label, n_frames, position, out_dir,
                      camera_keys=None, inspect_only=False, video_backend=None,
                      revision=None):
    LeRobotDataset = import_lerobot_dataset()

    print(f"\n=== Loading {repo_id} ===")
    kwargs = {}
    if video_backend:
        kwargs["video_backend"] = video_backend
    if revision:
        kwargs["revision"] = revision
    try:
        dataset = LeRobotDataset(repo_id, **kwargs)
    except TypeError:
        # Older lerobot versions don't accept these kwargs; fall back.
        if video_backend:
            os.environ["LEROBOT_VIDEO_BACKEND"] = video_backend
            print(f"(lerobot version doesn't accept video_backend kwarg; "
                  f"set LEROBOT_VIDEO_BACKEND={video_backend} instead)")
        dataset = LeRobotDataset(repo_id)

    if inspect_only:
        meta = getattr(dataset, "meta", None)
        info = getattr(meta, "info", {}) if meta else {}
        print("info keys:", list(info.keys()))
        print("features:", list(info.get("features", {}).keys()))
        print("total frames:", len(dataset))
        try:
            print("detected camera keys:", discover_camera_keys(dataset))
        except RuntimeError as e:
            print("camera key detection failed:", e)
        return []

    cam_keys = camera_keys or discover_camera_keys(dataset)
    print("Camera keys:", cam_keys)

    ranges = episode_index_ranges(dataset)
    print(f"Total episodes: {len(ranges)}")

    session_tag = repo_id.split("/")[-1]
    img_root = Path(out_dir) / session_tag
    img_root.mkdir(parents=True, exist_ok=True)

    records = []
    for ep_idx, (start, end) in tqdm(sorted(ranges.items()),
                                     desc=f"episodes[{session_tag}]"):
        ep_len = end - start
        take = min(n_frames, ep_len)
        if position == "first":
            global_indices = range(start, start + take)
        else:  # last
            global_indices = range(end - take, end)

        for slot, global_idx in enumerate(global_indices):
            sample = dataset[global_idx]
            row = {
                "episode_index": ep_idx,
                "frame_slot": slot,
                "position": position,
                "label": label,
                "source_repo": repo_id,
                "session_tag": session_tag,
            }
            for cam in cam_keys:
                img = to_pil(sample[cam])
                cam_safe = cam.replace(".", "_").replace("/", "_")
                fname = f"ep{ep_idx:04d}_{position}{slot:02d}_{cam_safe}.png"
                fpath = img_root / fname
                img.save(fpath)
                row[f"path_{cam_safe}"] = str(fpath)
            records.append(row)

    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--not-completed-repo", required=True, nargs="+",
                    help="One or more LeRobot repos labelled 0 (not completed)")
    ap.add_argument("--completed-repo", required=True, nargs="+",
                    help="One or more LeRobot repos labelled 1 (completed)")
    ap.add_argument("--n-frames", type=int, default=5)
    ap.add_argument("--position", choices=["first", "last"], default="first",
                    help="'first' = frames from episode start (per your request); "
                         "'last' = frames from episode end (recommended for a true "
                         "completion verifier)")
    ap.add_argument("--out-dir", default="./frames")
    ap.add_argument("--manifest", default=None,
                    help="Defaults to <out-dir>/manifest.csv")
    ap.add_argument("--camera-keys", nargs="*", default=None,
                    help="Override auto-detection, e.g. observation.images.camera_1")
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--video-backend", default=None, choices=["pyav", "torchcodec"],
                    help="Force a video decode backend. Use 'pyav' (after `pip "
                         "install av`) if torchcodec fails to find FFmpeg libs.")
    ap.add_argument("--revision", default=None,
                    help="Pin a repo branch/commit (e.g. 'main') to bypass the "
                         "codebase-version tag check, for repos you can't tag.")
    ap.add_argument("--inspect-only", action="store_true")
    args = ap.parse_args()

    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token

    manifest_path = Path(args.manifest or (Path(args.out_dir) / "manifest.csv"))

    all_records = []
    jobs = [(r, 0) for r in args.not_completed_repo] + [(r, 1) for r in args.completed_repo]
    for repo, label in jobs:
        all_records += extract_from_repo(
            repo, label=label, n_frames=args.n_frames, position=args.position,
            out_dir=args.out_dir, camera_keys=args.camera_keys,
            inspect_only=args.inspect_only, video_backend=args.video_backend,
            revision=args.revision,
        )

    if args.inspect_only:
        return

    df = pd.DataFrame(all_records)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_path, index=False)

    # Save a small extraction config for reproducibility.
    cfg = {
        "not_completed_repo": args.not_completed_repo,
        "completed_repo": args.completed_repo,
        "n_frames": args.n_frames,
        "position": args.position,
        "camera_columns": sorted(c for c in df.columns if c.startswith("path_")),
    }
    with open(manifest_path.parent / "extraction_config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"\nSaved manifest ({len(df)} rows) -> {manifest_path}")
    print(df.groupby(["session_tag", "label"]).agg(
        episodes=("episode_index", "nunique"),
        frames=("episode_index", "count"),
    ))


if __name__ == "__main__":
    sys.exit(main())
