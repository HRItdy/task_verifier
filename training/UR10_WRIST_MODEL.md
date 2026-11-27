# How `models/best_model.pt` was trained

The model is single-view (wrist camera only) and sees the first frame of each
episode. The episodes are recorded in reverse, so frame 0 is the end of the subtask.

| dataset (`ases200q2/...`) | label | episodes |
|---|---|---|
| `UR10_RTDE_SpaceMouse_EE_pick_and_place_object_tabletop_demo_v3_d455_s2` | 1 completed | 22 |
| `UR10_RTDE_SpaceMouse_EE_pick_and_place_object_tabletop_demo_v3_d455_s3` | 0 not completed | 50 |
| `UR10_RTDE_SpaceMouse_EE_pick_and_place_object_tabletop_demo_v3_d455_20261123-111956` | 0 not completed | 50 |

```bash
cd training
python extract_frames.py \
  --not-completed-repo ases200q2/UR10_RTDE_SpaceMouse_EE_pick_and_place_object_tabletop_demo_v3_d455_s3 \
                       ases200q2/UR10_RTDE_SpaceMouse_EE_pick_and_place_object_tabletop_demo_v3_d455_20261123-111956 \
  --completed-repo ases200q2/UR10_RTDE_SpaceMouse_EE_pick_and_place_object_tabletop_demo_v3_d455_s2 \
  --camera-keys observation.images.wrist --n-frames 1 --position first \
  --out-dir ./frames_ur10_wrist --revision main
python split_manifest.py --manifest frames_ur10_wrist/manifest.csv --inference-frac 0.2 --seed 42
python train.py --train-manifest frames_ur10_wrist/train_manifest.csv --epochs 30 --batch-size 16 --out checkpoints_ur10_wrist
python evaluate.py --checkpoint checkpoints_ur10_wrist/best_model.pt \
  --manifest frames_ur10_wrist/inference_manifest.csv --out checkpoints_ur10_wrist/inference_predictions.csv
python gradcam.py --checkpoint checkpoints_ur10_wrist/best_model.pt \
  --manifest frames_ur10_wrist/inference_manifest.csv --out checkpoints_ur10_wrist/gradcam   # --target not_completed
```

Training: ResNet18 (ImageNet init), backbone frozen for 2 epochs, BCE with
`pos_weight` = n_neg/n_pos ≈ 5.3 for the class imbalance, best checkpoint by
validation F1 with ties broken on validation loss.

**Held-out result:** 25/25 episodes correct (accuracy, F1 and ROC-AUC all 1.0).
**Caveat:** each label comes from different recording sessions, and Grad-CAM
shows the model partly attends to session cues: the operator's legs and the
floor visible through the gripper. Validate on a new session that has both
outcomes before trusting it.

To deploy a retrained model, copy `best_model.pt` and `train_config.json` into
`../models/`, or point the node's `model_path` parameter at them.
