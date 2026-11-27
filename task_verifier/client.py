"""Client helper for calling the verifier from YOUR package. Needs only rclpy +
std_srvs (no torch). Either depend on task_verifier, or copy this file.

    from task_verifier.client import VerifierClient

    # 1) inside a node callback (single-threaded executor is fine): non-blocking
    self.verifier = VerifierClient(self)
    self.verifier.verify_async(self.on_verified)      # on_verified(outcome)

    # 2) from a plain script / main thread (the node is NOT being spun elsewhere)
    outcome = VerifierClient(node).verify()
    if outcome.ok and outcome.completed: ...

Do NOT call verify() from inside a callback of a node that is being spun:
spin_until_future_complete would deadlock / raise. Use verify_async there.
"""

import json
from dataclasses import dataclass
from typing import Callable, Optional

import rclpy
from std_srvs.srv import Trigger


@dataclass
class VerifyOutcome:
    ok: bool                       # the check ran (camera frame received, model ran)
    completed: Optional[bool]      # verdict; None when ok is False
    probability: Optional[float]   # P(completed); None when ok is False
    error: str = ""

    @classmethod
    def from_response(cls, resp):
        if not resp.success:
            return cls(False, None, None, resp.message)
        data = json.loads(resp.message)
        return cls(True, bool(data["completed"]), float(data["probability"]))


class VerifierClient:
    def __init__(self, node, service_name: str = "verify_task",
                 wait_for_service_sec: float = 10.0, callback_group=None):
        self.node = node
        self.cli = node.create_client(Trigger, service_name, callback_group=callback_group)
        self.service_name = service_name
        self.wait_for_service_sec = wait_for_service_sec

    def _ready(self) -> bool:
        if self.cli.wait_for_service(timeout_sec=self.wait_for_service_sec):
            return True
        self.node.get_logger().error(
            f"verifier service '{self.service_name}' not available "
            f"(is `ros2 launch task_verifier verifier.launch.py` running?)")
        return False

    def verify_async(self, callback: Callable[[VerifyOutcome], None]):
        """Non-blocking. callback(VerifyOutcome) runs on the node's executor.
        Safe to call from inside any callback."""
        if not self.cli.service_is_ready() and not self._ready():
            callback(VerifyOutcome(False, None, None, "service not available"))
            return None

        def _done(fut):
            exc = fut.exception()
            callback(VerifyOutcome(False, None, None, repr(exc)) if exc
                     else VerifyOutcome.from_response(fut.result()))

        future = self.cli.call_async(Trigger.Request())
        future.add_done_callback(_done)
        return future

    def verify(self, timeout_sec: float = 10.0) -> VerifyOutcome:
        """Blocking. Only from a thread where the node is not already being spun."""
        if not self._ready():
            return VerifyOutcome(False, None, None, "service not available")
        future = self.cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout_sec)
        if not future.done():
            return VerifyOutcome(False, None, None, f"no reply within {timeout_sec}s")
        if future.exception():
            return VerifyOutcome(False, None, None, repr(future.exception()))
        return VerifyOutcome.from_response(future.result())
