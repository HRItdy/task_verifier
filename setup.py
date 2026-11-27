from glob import glob

from setuptools import setup

package_name = "task_verifier"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/models", glob("models/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Vision-based task-completion verifier (ROS 2 node + Python API)",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "verifier_node = task_verifier.verifier_node:main",
            "verify_image = task_verifier.cli:main",
            "fake_camera = task_verifier.fake_camera:main",
            "example_client = task_verifier.example_client:main",
        ],
    },
)
