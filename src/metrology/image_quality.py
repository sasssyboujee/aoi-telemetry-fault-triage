from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class ImageQualityMetrics:
    mean_luma: float
    contrast_std: float
    laplacian_sharpness: float


def measure_image_quality(image_bgr: np.ndarray) -> ImageQualityMetrics:
    """Compute deterministic luminance, contrast, and focus sharpness metrics."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return ImageQualityMetrics(
        mean_luma=round(mean_luma, 3),
        contrast_std=round(contrast_std, 3),
        laplacian_sharpness=round(laplacian_var, 3),
    )
