# Task-Completion Verifier — train / inference split pipeline

Based on the v1 codebase, extended with an explicit episode-level split into
a **training set** and a held-out **inference set** that the model never sees
during training.

Labels: 0 = not completed (`...v3_20260625-135224_filtered`),
1 = completed (`...pick_and_place_object_Easy_filtered`).

## Pipeline (run in order)

You already have `frames/manifest.csv` from extraction, so start at step 1.
The split/train/eval code auto-detects the camera path columns, so it works
with the manifest you already extracted — no re-extraction needed.

```bash
cd src

# 1. Split episodes 80/20 into train and inference manifests (stratified by label)
python split_manifest.py --manifest ../frames/manifest.csv --inference-frac 0.2 --seed 42
#    -> ../frames/train_manifest.csv
#    -> ../frames/inference_manifest.csv
#    -> ../frames/split_info.json   (exact episode lists, reproducible)

# 2. Train on the training manifest only
#    (train.py internally holds out 15% of TRAINING episodes as a validation
#     subset for checkpoint selection; the inference set is untouched)
python train.py --train-manifest ../frames/train_manifest.csv \
    --epochs 20 --out ../checkpoints

# 3. Evaluate on the held-out inference set
python evaluate.py --checkpoint ../checkpoints/best_model.pt \
    --manifest ../frames/inference_manifest.csv \
    --out ../checkpoints/inference_predictions.csv

# 4. (optional) score a single new frame pair
python infer.py --checkpoint ../checkpoints/best_model.pt --img1 c1.png --img2 c2.png
```

`evaluate.py` reports both frame-level metrics and **episode-level** metrics
(mean probability over an episode's frames, thresholded at 0.5 — usually the
number you actually care about), plus a per-session breakdown and a list of
misclassified episodes to inspect.

## Data hygiene guarantees

- Frames from one episode never straddle train/inference (split is by episode).
- Within training, the validation subset used for checkpoint selection is
  also grouped by episode.
- `split_info.json` records the exact episode assignment so the split is
  reproducible and auditable.

## The caveat that still applies

Each label comes from exactly one recording session, and you're using
first-of-episode frames, where a "completed" episode's frame shows the scene
*before* completion. High inference accuracy therefore doesn't prove the model
reads task state — it may be fingerprinting the session (lighting, start pose,
background). The per-session breakdown in `evaluate.py` output and inspection
of misclassified episodes are your first checks; a third, independently
recorded session is the real test before using this as a success signal.

## Files

| File | Purpose |
|---|---|
| `src/extract_frames.py` | (already run) dataset download + frame dump + manifest |
| `src/split_manifest.py` | episode-level stratified split -> train/inference manifests |
| `src/dataset.py` | Torch Dataset over a manifest (auto-detects the two camera columns) |
| `src/model.py` | shared-backbone dual-view classifier |
| `src/train.py` | training on train_manifest with internal grouped validation |
| `src/evaluate.py` | frame- and episode-level metrics on inference_manifest |
| `src/infer.py` | single-pair scoring |
| `src/pipeline_test.py` | synthetic end-to-end test of split -> train -> evaluate |

## Sanity check without downloading anything

```bash
cd src && python pipeline_test.py
```

Builds a synthetic dataset, splits, trains 2 epochs, evaluates; verifies file
outputs and episode non-overlap. (Passes in ~a minute on CPU.)
