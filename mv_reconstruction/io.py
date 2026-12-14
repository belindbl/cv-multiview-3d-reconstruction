from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_grayscale_images(paths: tuple[Path, ...]) -> dict[int, np.ndarray]:
    images: dict[int, np.ndarray] = {}
    missing: list[str] = []

    for index, path in enumerate(paths):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            missing.append(str(path))
            continue
        images[index] = image

    if missing:
        raise FileNotFoundError(f"Could not load image files: {', '.join(missing)}")
    return images

