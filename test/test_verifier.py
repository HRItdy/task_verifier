"""Offline tests (no ROS graph needed):  python -m pytest test/"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from task_verifier import TaskVerifier
from task_verifier.ros_image import image_msg_to_rgb

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def verifier():
    return TaskVerifier(device="cpu")


def test_completed_frame(verifier):
    r = verifier.predict(DATA / "completed_s2_ep2.png")
    assert r.completed and r.probability > 0.5


def test_not_completed_frame(verifier):
    r = verifier.predict(DATA / "not_completed_s3_ep1.png")
    assert not r.completed and r.probability < 0.5


def _msg(arr, enc, pad=0):
    h, w, c = arr.shape
    rows = np.zeros((h, w * c + pad), np.uint8)
    rows[:, :w * c] = arr.reshape(h, w * c)
    return SimpleNamespace(encoding=enc, height=h, width=w, step=w * c + pad, data=rows.tobytes())


def test_image_conversion():
    rgb = np.random.default_rng(0).integers(0, 255, (4, 5, 3), dtype=np.uint8)
    assert np.array_equal(image_msg_to_rgb(_msg(rgb, "rgb8")), rgb)
    assert np.array_equal(image_msg_to_rgb(_msg(rgb[..., ::-1].copy(), "bgr8", pad=3)), rgb)
    bgra = np.concatenate([rgb[..., ::-1], np.full((4, 5, 1), 255, np.uint8)], axis=2)
    assert np.array_equal(image_msg_to_rgb(_msg(bgra, "bgra8")), rgb)
