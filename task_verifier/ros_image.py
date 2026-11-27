"""sensor_msgs/Image -> RGB numpy array without cv_bridge (cv_bridge on
Humble breaks if numpy 2 is ever installed into the environment)."""

import numpy as np

_CHANNELS = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}


def image_msg_to_rgb(msg) -> np.ndarray:
    enc = msg.encoding.lower()
    if enc not in _CHANNELS:
        raise ValueError(f"Unsupported image encoding '{msg.encoding}' "
                         f"(supported: {sorted(_CHANNELS)})")
    c = _CHANNELS[enc]
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    # respect row padding (step may exceed width * channels)
    img = buf.reshape(msg.height, msg.step)[:, :msg.width * c].reshape(msg.height, msg.width, c)
    if enc == "rgb8":
        return img.copy()
    if enc == "bgr8":
        return img[..., ::-1].copy()
    if enc == "rgba8":
        return img[..., :3].copy()
    if enc == "bgra8":
        return img[..., 2::-1].copy()
    return np.repeat(img, 3, axis=2)  # mono8
