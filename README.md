# task_verifier

ROS 2 (Humble) package that judges, from **one wrist-camera frame**, whether the
current subtask is completed, and publishes the verdict on **`verified_result`**.

Typical use: your controller moves the robot to its home pose, then triggers the
check. The node takes the next wrist-camera frame that arrives after the
trigger, runs the classifier (ResNet18 at 224×224, about 30–55 ms per check on an RTX 3090) and publishes.

## Repository layout

| path | what |
|---|---|
| `task_verifier/` | ROS 2 node, offline API, client helper (`client.py`), example (`example_client.py`) |
| `models/` | trained model + `train_config.json` |
| `config/`, `launch/` | parameters and launch file |
| `install.sh` | one-shot workstation installer |
| `training/` | data extraction / training / evaluation / Grad-CAM code (see `training/UR10_WRIST_MODEL.md`); ignored by colcon |

## Install (new workstation)

Needs Ubuntu 22.04, ROS 2 Humble at `/opt/ros/humble`, and internet access for pip. `python3-venv` is optional: without it the installer bootstraps pip itself, so no sudo is needed.

```bash
git clone git@github.com:HRItdy/task_verifier.git
cd task_verifier
./install.sh                 # -> ~/task_verifier_ws  (or: ./install.sh /path/to/ws)
# CPU-only machine:  TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu ./install.sh
```

The script:
- creates `<ws>/.venv`, which can still see the ROS Python packages
- pip-installs torch into that venv, leaving the system Python untouched
- links this package into `<ws>/src` and builds it with colcon
- runs a self-test on the two sample frames in `test/data/`

Then, in **every terminal** that runs the verifier:

```bash
source ~/task_verifier_ws/setup_verifier.bash
```

## Run

```bash
ros2 launch task_verifier verifier.launch.py image_topic:=/camera/wrist/color/image_raw
```

Other settings live in `config/verifier.yaml`. To change them, copy the file
and pass `params_file:=/path/to/my.yaml`.

| parameter | default | meaning |
|---|---|---|
| `image_topic` | `/camera/wrist/color/image_raw` | wrist D455 colour stream (`rgb8`/`bgr8`/`rgba8`/`bgra8`/`mono8`) |
| `service_name` | `verify_task` | `std_srvs/Trigger` service |
| `trigger_topic` | `verify_task/trigger` | `std_msgs/Empty` trigger topic |
| `result_topic` | `verified_result` | `std_msgs/Bool` verdict; `<result_topic>/probability` (`Float32`) |
| `threshold` | `0.5` | P(completed) above this counts as completed |
| `device` | `auto` | `auto`, `cuda` or `cpu` |
| `wait_for_fresh_frame` | `true` | use only a frame that arrives *after* the trigger, never a stale buffered one |
| `settle_time_sec` | `0.0` | extra delay after the trigger, e.g. to let the arm stop vibrating |
| `frame_timeout_sec` | `2.0` | fail if no frame arrives within this time |
| `save_dir` | `""` | if set, every judged frame is saved there with its verdict, for auditing |
| `model_path` | `""` | `""` uses the model shipped with the package (`models/best_model.pt`) |

## Trigger it from your package

**Option A: service, with the client helper (recommended).** The helper,
`task_verifier/client.py`, needs only `rclpy` and `std_srvs`, not torch.
Add `<exec_depend>task_verifier</exec_depend>` to your package, or just copy
`client.py` into it.

```python
from task_verifier.client import VerifierClient

class MyTaskNode(Node):
    def __init__(self):
        super().__init__("my_task_node")
        self.verifier = VerifierClient(self)           # service "verify_task"

    def after_reaching_home(self):                     # call from any callback
        self.verifier.verify_async(self.on_verified)   # non-blocking

    def on_verified(self, outcome):
        if not outcome.ok:                             # camera/verifier problem, NOT a task failure
            self.get_logger().error(outcome.error); return
        if outcome.completed:                          # outcome.probability = P(completed)
            ...  # next subtask
        else:
            ...  # retry / recover
```

From a plain script, where the node isn't being spun elsewhere, there is a
blocking call: `outcome = VerifierClient(node).verify()`. Don't call
`verify()` inside a callback; use `verify_async` there.

A complete example covering run subtask → move home → verify → next or retry
is in `task_verifier/example_client.py`:

```bash
ros2 run task_verifier example_client           # event-driven sequencer example
ros2 run task_verifier example_client --once    # one blocking call, prints the outcome
```

The raw service is `std_srvs/Trigger`. In the reply, `success` means the check
ran (it is NOT the verdict), and `message` is JSON such as
`{"completed": true, "probability": 0.99, "threshold": 0.5}`.

**Option B: fire and forget.** Publish `std_msgs/Empty` on
`verify_task/trigger` and subscribe to `verified_result` (`std_msgs/Bool`).

From the shell:

```bash
ros2 service call /verify_task std_srvs/srv/Trigger
ros2 topic pub --once /verify_task/trigger std_msgs/msg/Empty
ros2 topic echo /verified_result
```

If no frame arrives, nothing is published on `verified_result`. The service
returns `success=False` and the node logs an error. A missing camera is never
reported as "not completed".

## Without ROS

```bash
ros2 run task_verifier verify_image frame.png          # CLI
```
```python
from task_verifier import TaskVerifier
r = TaskVerifier().predict(rgb_uint8_hwc)               # or a PIL image / file path
r.completed, r.probability
```

## Test without the robot

```bash
ros2 run task_verifier fake_camera --image test/data/completed_s2_ep2.png &
ros2 launch task_verifier verifier.launch.py
ros2 service call /verify_task std_srvs/srv/Trigger
python -m pytest test/                                   # offline unit tests
```

## Model and limitations

- `models/best_model.pt` is a single-view ResNet18 trained by
  `ds-rfm/keyevent` on the first wrist frame of each episode, using
  `ases200q2/UR10_RTDE_SpaceMouse_EE_pick_and_place_object_tabletop_demo_v3_d455_{s2 (success), s3, 20261123-111956 (failure)}`.
- Input must match training: the wrist D455 colour stream at 640×480. The node
  warns once if the resolution differs. The image is resized to 224×224 with no crop.
- **Validate before trusting it.** Each label came from separate recording
  sessions, and Grad-CAM shows the model partly using session cues such as the
  operator's legs and floor area. Test on a new session that has both outcomes
  before relying on it, and keep `save_dir` on early in deployment so the
  frames can be reviewed.
- To swap in a retrained model, set `model_path` to the new `best_model.pt`.
  Keep its `train_config.json` next to it.
