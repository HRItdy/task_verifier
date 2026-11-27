# Complete run instructions — from a fresh machine to a trained verifier

Everything below happens on YOUR machine (Linux box with the conda env, or
Colab). Commands assume you unzipped this package to a folder called
`task_verifier_split/` and run from inside it unless stated otherwise.

---

## Step 0 — Environment setup (one time)

```bash
# a fresh conda env (skip if reusing your existing RFM_I env)
conda create -n verifier python=3.10 -y
conda activate verifier

# install dependencies
pip install -r requirements.txt

# video decoding backend — pick ONE of:
# (A) recommended: FFmpeg 7 via conda, keeps lerobot's default torchcodec backend
conda install -c conda-forge "ffmpeg=7" -y
# (B) alternative: PyAV, bundles its own ffmpeg, no system libs needed
pip install av      # then add --video-backend pyav to the extract command below
```

## Step 1 — Hugging Face login (one time)

The "not completed" dataset is private to your account, so authenticate:

```bash
huggingface-cli login        # paste a token with read access from hf.co/settings/tokens
```

## Step 2 — Work around the missing version tag on the "completed" repo

LeRobot refuses to load a dataset repo that isn't git-tagged with its codebase
version, and `...pick_and_place_object_Easy_filtered` is missing the tag.
That repo belongs to someone else, so you can't tag it (tagging returns
403 Forbidden). Instead, add `--revision main` to the extract command in
step 4 — it pins loading to the repo's main branch, bypassing the tag check.
This is safe here because the repo's info.json declares codebase_version
v3.0, the same format your own dataset uses.

Fallback if `--revision main` is rejected by your lerobot version: mirror the
repo into your own namespace once, tag YOUR copy with v3.0 using
`HfApi().create_tag(your_copy, tag="v3.0", repo_type="dataset")`, and point
`--completed-repo` at your copy.

## Step 3 — Optional but recommended: sanity-check the pipeline offline

Runs the whole split → train → evaluate chain on synthetic images in ~a
minute, no downloads. If this passes, the machinery on your machine is fine.

```bash
cd src
python pipeline_test.py
cd ..
```

Expect the final line: `PIPELINE TEST PASSED: split -> train -> evaluate all working`.

## Step 4 — Extract frames from both datasets

First 5 frames of every episode, both cameras, from both repos:

```bash
python src/extract_frames.py \
  --not-completed-repo ases200q2/UR5_RTDE_SpaceMouse_EE_v3_20260625-135224_filtered \
  --completed-repo ases200q2/UR5_RTDE_SpaceMouse_EE_pick_and_place_object_Easy_filtered \
  --n-frames 5 --position first \
  --out-dir ./frames \
  --revision main
```

If you chose PyAV in step 0, append `--video-backend pyav`.

Expected output: a progress bar per dataset (97 episodes for the first),
then a summary table, and these files:

```
frames/
  UR5_RTDE_SpaceMouse_EE_v3_20260625-135224_filtered/          *.png
  UR5_RTDE_SpaceMouse_EE_pick_and_place_object_Easy_filtered/  *.png
  manifest.csv
  extraction_config.json
```

(You already ran extraction for the first dataset earlier; that data is
cached under `~/.cache/huggingface/lerobot/`, so the redo is fast.)

## Step 5 — Split into training set and inference set

Whole episodes (all their frames together) go 80/20 into train vs held-out
inference, stratified so both sides keep the same label ratio:

```bash
cd src
python split_manifest.py --manifest ../frames/manifest.csv \
    --inference-frac 0.2 --seed 42
```

Produces `../frames/train_manifest.csv`, `../frames/inference_manifest.csv`,
and `../frames/split_info.json` (exact episode assignment, for auditability).
The printed tables should show both labels present on both sides.

## Step 6 — Train

```bash
python train.py --train-manifest ../frames/train_manifest.csv \
    --epochs 20 --out ../checkpoints
```

What happens: 15% of the TRAINING episodes are held aside internally as a
validation subset for checkpoint selection (the inference set is never read
here); the ImageNet-pretrained ResNet18 backbone stays frozen for 2 epochs,
then fine-tunes at a lower LR. Best checkpoint by validation F1 lands at
`../checkpoints/best_model.pt`. On a GPU this takes a few minutes; CPU works
too, just slower. If you're GPU-training, batch size 16 is conservative —
`--batch-size 64` is fine on anything modern.

## Step 7 — Evaluate on the held-out inference set

```bash
python evaluate.py --checkpoint ../checkpoints/best_model.pt \
    --manifest ../frames/inference_manifest.csv \
    --out ../checkpoints/inference_predictions.csv
```

Reports frame-level accuracy/F1/AUC and — usually the number you want —
EPISODE-level accuracy (mean probability over each episode's 5 frames,
thresholded at 0.5), plus per-session accuracy and a list of misclassified
episodes. Also writes per-frame and per-episode prediction CSVs.

## Step 8 — Use the model on new frames

```bash
python infer.py --checkpoint ../checkpoints/best_model.pt \
    --img1 /path/to/camera_1_frame.png --img2 /path/to/camera_2_frame.png
# -> P(completed) = 0.87  ->  COMPLETED
```

---

## Reading the results honestly

Each label maps to exactly one recording session, and first-of-episode frames
in the "completed" set show the scene BEFORE completion. So near-perfect
inference accuracy is expected and does NOT prove the model reads task state —
it may be fingerprinting session-level cues (lighting, object start pose,
background). Sanity checks, in increasing strength:

1. The per-session accuracy printout in step 7 — perfect separation on both
   sessions is a warning sign, not a victory lap.
2. Eyeball the misclassified episodes it lists (if any).
3. The real test: record a third session and evaluate on it, or re-extract
   with `--position last` so labels align with visible end states.

## Troubleshooting quick reference

| Symptom | Fix |
|---|---|
| `Could not load libtorchcodec` / `libavutil.so.* not found` | Step 0 option A (`conda install -c conda-forge "ffmpeg=7"`) or option B (`pip install av` + `--video-backend pyav`) |
| `RevisionNotFoundError: dataset must be tagged` | `--revision main` on the extract command (repo you don't own); tag it directly only for repos you own |
| `403 Forbidden` when tagging a repo | You don't own it — use `--revision main` instead, or mirror to your namespace and tag the copy |
| `401 Unauthorized` / repo not found during download | `huggingface-cli login` with a token that can read the private repo |
| torchcodec still failing after FFmpeg install | `pip install -U torchcodec` to match your torch version |
| `Expected exactly 2 camera columns` | Your manifest has ≠2 `path_*` columns — check `extraction_config.json`, re-extract with `--camera-keys` listing exactly two |
| OOM during training | Lower `--batch-size`, or `--backbone mobilenet_v3_small` |
