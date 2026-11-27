"""verifier_node: on trigger, grab the wrist-camera frame and publish whether
the current (sub)task is completed.

Triggers (either works; both run the same check):
  * service  ~/verify_task    std_srvs/srv/Trigger   (caller gets the answer back)
  * topic    verify_task/trigger  std_msgs/msg/Empty

Outputs:
  * verified_result              std_msgs/msg/Bool     True = completed
  * verified_result/probability  std_msgs/msg/Float32  P(completed)
  * Trigger response: success = check ran OK (NOT the verdict);
    message = JSON {"completed": bool, "probability": float, "threshold": float}

If no frame is available the check fails: nothing is published to
verified_result, the service returns success=False, and an error is logged.
"""

import threading
import time
from datetime import datetime
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Empty, Float32
from std_srvs.srv import Trigger

from .ros_image import image_msg_to_rgb
from .verifier import TRAIN_RESOLUTION, TaskVerifier


class VerifierNode(Node):
    def __init__(self):
        super().__init__("task_verifier")
        p = self.declare_parameter
        p("image_topic", "/camera/wrist/color/image_raw")
        p("trigger_topic", "verify_task/trigger")
        p("service_name", "verify_task")
        p("result_topic", "verified_result")
        p("model_path", "")          # "" -> model shipped with the package
        p("device", "auto")          # auto | cuda | cpu
        p("threshold", 0.5)
        p("wait_for_fresh_frame", True)  # use a frame that ARRIVES after the trigger
        p("settle_time_sec", 0.0)    # extra wait after trigger before taking the frame
        p("frame_timeout_sec", 2.0)
        p("save_dir", "")            # if set, save every judged frame here (audit/debug)
        g = lambda n: self.get_parameter(n).value

        self.verifier = TaskVerifier(model_path=g("model_path") or None,
                                     device=g("device"), threshold=g("threshold"))
        self.get_logger().info(f"Loaded {self.verifier.model_path} on {self.verifier.device} "
                               f"(threshold={self.verifier.threshold})")

        self.fresh = bool(g("wait_for_fresh_frame"))
        self.settle = float(g("settle_time_sec"))
        self.timeout = float(g("frame_timeout_sec"))
        self.save_dir = Path(g("save_dir")).expanduser() if g("save_dir") else None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

        self._cv = threading.Condition()
        self._latest, self._seq = None, 0
        self._infer_lock = threading.Lock()
        self._warned_res = False

        img_group = MutuallyExclusiveCallbackGroup()
        trig_group = ReentrantCallbackGroup()
        self.image_topic = g("image_topic")
        self.create_subscription(Image, self.image_topic, self._on_image,
                                 qos_profile_sensor_data, callback_group=img_group)
        self.create_subscription(Empty, g("trigger_topic"), self._on_trigger_topic, 10,
                                 callback_group=trig_group)
        self.create_service(Trigger, g("service_name"), self._on_trigger_srv,
                            callback_group=trig_group)
        self.result_pub = self.create_publisher(Bool, g("result_topic"), 10)
        self.prob_pub = self.create_publisher(Float32, g("result_topic") + "/probability", 10)

        self.get_logger().info(
            f"Ready. image={self.image_topic}  trigger: service '{g('service_name')}' or "
            f"topic '{g('trigger_topic')}'  ->  result: '{g('result_topic')}'")

    # ------------------------------------------------------------------ frames
    def _on_image(self, msg):
        with self._cv:
            self._latest = msg
            self._seq += 1
            self._cv.notify_all()

    def _get_frame(self):
        if self.settle > 0:
            time.sleep(self.settle)
        with self._cv:
            start_seq = self._seq
            if not self.fresh and self._latest is not None:
                return self._latest
            ok = self._cv.wait_for(lambda: self._seq > start_seq, timeout=self.timeout)
            return self._latest if ok else None

    # ------------------------------------------------------------------ check
    def _verify(self):
        """Returns (result, error_str)."""
        msg = self._get_frame()
        if msg is None:
            return None, (f"no frame received on '{self.image_topic}' within "
                          f"{self.timeout:.1f}s")
        try:
            rgb = image_msg_to_rgb(msg)
        except ValueError as e:
            return None, str(e)
        if (rgb.shape[1], rgb.shape[0]) != TRAIN_RESOLUTION and not self._warned_res:
            self.get_logger().warn(
                f"Frame is {rgb.shape[1]}x{rgb.shape[0]}, model was trained on "
                f"{TRAIN_RESOLUTION[0]}x{TRAIN_RESOLUTION[1]}; predictions may degrade.")
            self._warned_res = True
        with self._infer_lock:
            t0 = time.perf_counter()
            res = self.verifier.predict(rgb)
            dt = (time.perf_counter() - t0) * 1e3

        self.result_pub.publish(Bool(data=bool(res.completed)))
        self.prob_pub.publish(Float32(data=float(res.probability)))
        self.get_logger().info(
            f"{'COMPLETED' if res.completed else 'NOT COMPLETED'}  "
            f"P(completed)={res.probability:.3f}  ({dt:.0f} ms)")
        if self.save_dir:
            from PIL import Image as PILImage
            name = (f"{datetime.now():%Y%m%d-%H%M%S-%f}_"
                    f"{'completed' if res.completed else 'not_completed'}_p{res.probability:.3f}.png")
            PILImage.fromarray(rgb).save(self.save_dir / name)
        return res, None

    def _on_trigger_srv(self, request, response):
        res, err = self._verify()
        response.success = res is not None
        response.message = res.to_json() if res else err
        if err:
            self.get_logger().error(f"Verification failed: {err}")
        return response

    def _on_trigger_topic(self, _msg):
        _, err = self._verify()
        if err:
            self.get_logger().error(f"Verification failed: {err}")


def main(args=None):
    rclpy.init(args=args)
    node = VerifierNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
