"""verify_image: offline check of image files (no ROS needed).

    ros2 run task_verifier verify_image frame1.png frame2.png
    python -m task_verifier.cli frame.png --threshold 0.5
"""

import argparse

from .verifier import TaskVerifier


def main():
    ap = argparse.ArgumentParser(description="Judge task completion from wrist-camera images")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default=None, help="checkpoint (default: packaged model)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    v = TaskVerifier(args.model, device=args.device, threshold=args.threshold)
    for path in args.images:
        r = v.predict(path)
        print(f"{path}: P(completed)={r.probability:.3f} -> "
              f"{'COMPLETED' if r.completed else 'NOT COMPLETED'}")


if __name__ == "__main__":
    main()
