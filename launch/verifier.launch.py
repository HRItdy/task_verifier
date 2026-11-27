"""ros2 launch task_verifier verifier.launch.py [image_topic:=...] [params_file:=my.yaml]

All other settings (threshold, device, save_dir, ...) live in the params file;
copy config/verifier.yaml, edit it, and pass params_file:=.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory("task_verifier"),
                                  "config", "verifier.yaml")
    params_file = LaunchConfiguration("params_file")
    image_topic = LaunchConfiguration("image_topic")
    has_topic = PythonExpression(["'", image_topic, "' != ''"])

    def node(extra, condition):
        return Node(package="task_verifier", executable="verifier_node", name="task_verifier",
                    output="screen", parameters=[params_file] + extra, condition=condition)

    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=default_params),
        DeclareLaunchArgument("image_topic", default_value="",
                              description="Override the image topic from the params file"),
        node([{"image_topic": ParameterValue(image_topic, value_type=str)}], IfCondition(has_topic)),
        node([], UnlessCondition(has_topic)),
    ])
