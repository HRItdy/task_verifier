"""Example of how a task-sequencing node in YOUR package uses the verifier.

Flow: move to home -> verify -> next subtask if completed, else retry (up to N).
Replace `move_to_home()` / `run_subtask()` with your real robot code.

    ros2 run task_verifier example_client            # the event-driven node below
    ros2 run task_verifier example_client --once     # one blocking call, print, exit
"""

import sys

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool

from task_verifier.client import VerifierClient


class TaskSequencer(Node):
    MAX_RETRIES = 2

    def __init__(self):
        super().__init__("task_sequencer_example")
        self.verifier = VerifierClient(self)          # service "verify_task"
        self.retries = 0
        # Optional: anyone (e.g. a logger/UI) can also watch the published verdict.
        self.create_subscription(Bool, "verified_result",
                                 lambda m: self.get_logger().info(f"[topic] verified_result={m.data}"),
                                 10)
        self._start = self.create_timer(1.0, self.start_subtask)  # kick off once

    # ---- your robot code goes here -------------------------------------------
    def run_subtask(self):
        self.get_logger().info("Running subtask ... (placeholder)")

    def move_to_home(self):
        self.get_logger().info("Moving to home position ... (placeholder)")
        # e.g. send a MoveIt / RTDE goal and wait until it is reached

    # --------------------------------------------------------------------------
    def start_subtask(self):
        self._start.cancel()
        self.run_subtask()
        self.move_to_home()
        # Robot is at home and still -> ask the verifier (non-blocking).
        self.verifier.verify_async(self.on_verified)

    def on_verified(self, outcome):
        if not outcome.ok:
            # Camera/verifier problem -- NOT a task failure. Decide your policy.
            self.get_logger().error(f"Verifier error: {outcome.error}")
            return
        self.get_logger().info(f"completed={outcome.completed}  P={outcome.probability:.3f}")
        if outcome.completed:
            self.get_logger().info("Subtask done -> proceed to next subtask")
        elif self.retries < self.MAX_RETRIES:
            self.retries += 1
            self.get_logger().warn(f"Not completed -> retry {self.retries}/{self.MAX_RETRIES}")
            self._start = self.create_timer(0.5, self.start_subtask)
        else:
            self.get_logger().error("Still not completed after retries -> ask for help")


def main(args=None):
    rclpy.init(args=args)
    if "--once" in sys.argv:
        node = Node("verify_once")
        out = VerifierClient(node).verify()
        print(out)
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(0 if out.ok else 1)

    node = TaskSequencer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
