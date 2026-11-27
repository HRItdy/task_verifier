"""ROS-independent inference API.

    from task_verifier import TaskVerifier
    v = TaskVerifier()                      # packaged wrist-camera model
    result = v.predict(rgb_uint8_hwc)       # numpy HxWx3, RGB order
    result.completed, result.probability
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .model import CompletionClassifier

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Resolution of the frames the packaged model was trained on (D455 wrist cam).
TRAIN_RESOLUTION = (640, 480)  # (width, height)


def default_model_path() -> Path:
    """Model shipped with the package: <share>/task_verifier/models/best_model.pt
    when installed via colcon, else <repo>/models/best_model.pt."""
    try:
        from ament_index_python.packages import get_package_share_directory
        p = Path(get_package_share_directory("task_verifier")) / "models" / "best_model.pt"
        if p.exists():
            return p
    except Exception:
        pass
    return Path(__file__).resolve().parent.parent / "models" / "best_model.pt"


@dataclass
class VerificationResult:
    completed: bool
    probability: float  # P(completed)
    threshold: float

    def to_json(self) -> str:
        return json.dumps({"completed": self.completed,
                           "probability": round(self.probability, 4),
                           "threshold": self.threshold})


class TaskVerifier:
    def __init__(self, model_path: Optional[Union[str, Path]] = None,
                 device: str = "auto", threshold: float = 0.5):
        model_path = Path(model_path) if model_path else default_model_path()
        if not model_path.exists():
            raise FileNotFoundError(f"Verifier checkpoint not found: {model_path}")
        cfg_path = model_path.with_name("train_config.json")
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

        self.n_views = int(cfg.get("n_views", 2))
        if self.n_views != 1:
            raise ValueError(f"Packaged API expects a single-view (wrist) model; "
                             f"checkpoint has n_views={self.n_views}")
        self.image_size = int(cfg.get("image_size", 224))
        self.threshold = float(threshold)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model = CompletionClassifier(cfg.get("backbone", "resnet18"), self.n_views)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.model_path = model_path

        # Identical to the eval transform used in training (dataset.build_transforms).
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.predict(np.zeros((TRAIN_RESOLUTION[1], TRAIN_RESOLUTION[0], 3), np.uint8))  # warm-up

    @torch.no_grad()
    def predict(self, image: Union[np.ndarray, Image.Image, str, Path]) -> VerificationResult:
        """image: RGB uint8 HxWx3 array, PIL image, or path to an image file."""
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)
        prob = torch.sigmoid(self.model(x)).item()
        return VerificationResult(completed=prob > self.threshold, probability=prob,
                                  threshold=self.threshold)
