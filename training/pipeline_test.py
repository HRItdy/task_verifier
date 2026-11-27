"""Full-pipeline smoke test with synthetic data (no HF download needed):
manifest -> split_manifest.py -> train.py (2 epochs) -> evaluate.py.
Run from src/: python pipeline_test.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def make_synthetic_manifest(root: Path, n_eps=10, n_frames=3):
    rows = []
    rng = np.random.default_rng(0)
    for label, tag in [(0, "sessA_notdone"), (1, "sessB_done")]:
        d = root / tag
        d.mkdir(parents=True, exist_ok=True)
        for ep in range(n_eps):
            for f in range(n_frames):
                row = {"episode_index": ep, "frame_slot": f, "position": "first",
                       "label": label, "source_repo": tag, "session_tag": tag}
                for cam in ["observation_images_camera_1", "observation_images_camera_2"]:
                    arr = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
                    arr[..., label] = np.clip(arr[..., label] + 80, 0, 255)  # class tint
                    p = d / f"ep{ep}_f{f}_{cam}.png"
                    Image.fromarray(arr).save(p)
                    row[f"path_{cam}"] = str(p)
                rows.append(row)
    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def run(cmd):
    print("\n$ " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-2500:])
    if r.returncode != 0:
        print(r.stderr[-2500:])
        sys.exit(f"FAILED: {' '.join(cmd)}")


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        manifest = make_synthetic_manifest(root)

        run([sys.executable, "split_manifest.py", "--manifest", str(manifest),
             "--inference-frac", "0.2", "--seed", "42"])

        train_m = root / "train_manifest.csv"
        infer_m = root / "inference_manifest.csv"
        assert train_m.exists() and infer_m.exists()

        # verify no episode overlap between train and inference manifests
        tr = pd.read_csv(train_m); inf = pd.read_csv(infer_m)
        tr_eps = set(tr.session_tag + "_" + tr.episode_index.astype(str))
        inf_eps = set(inf.session_tag + "_" + inf.episode_index.astype(str))
        assert not (tr_eps & inf_eps), "episode leakage between train and inference!"
        print(f"split OK: {len(tr_eps)} train eps / {len(inf_eps)} inference eps, no overlap")

        ckpt_dir = root / "ckpt"
        run([sys.executable, "train.py", "--train-manifest", str(train_m),
             "--epochs", "2", "--freeze-epochs", "1", "--batch-size", "8",
             "--image-size", "64", "--num-workers", "0", "--no-pretrained",
             "--out", str(ckpt_dir)])
        assert (ckpt_dir / "best_model.pt").exists()

        run([sys.executable, "evaluate.py",
             "--checkpoint", str(ckpt_dir / "best_model.pt"),
             "--manifest", str(infer_m), "--image-size", "64",
             "--out", str(root / "preds.csv")])
        assert (root / "preds.csv").exists()
        assert (root / "preds_episode_level.csv").exists()

    print("\nPIPELINE TEST PASSED: split -> train -> evaluate all working")


if __name__ == "__main__":
    main()
