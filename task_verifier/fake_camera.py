"""fake_camera: publish an image file as a camera stream (for testing without hardware).

    ros2 run task_verifier fake_camera --image frame.png --topic /camera/wrist/color/image_raw
"""

import argparse

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from PIL import Image as PILImage
from rclpy.node import Node
from sensor_msgs.msg import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--topic", default="/camera/wrist/color/image_raw")
    ap.add_argument("--rate", type=float, default=15.0)
    args, ros_args = ap.parse_known_args()

    rclpy.init(args=ros_args)
    node = Node("fake_camera")
    pub = node.create_publisher(Image, args.topic, 10)
    rgb = np.asarray(PILImage.open(args.image).convert("RGB"))
    h, w, _ = rgb.shape

    def tick():
        msg = Image(height=h, width=w, encoding="rgb8", is_bigendian=0, step=w * 3,
                    data=rgb.tobytes())
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = "wrist_camera"
        pub.publish(msg)

    node.create_timer(1.0 / args.rate, tick)
    node.get_logger().info(f"Publishing {args.image} ({w}x{h}) on {args.topic} at {args.rate} Hz")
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
