"""Image filters built on OpenCV and NumPy.

Every filter takes a BGR image (as loaded by ``cv2.imread``) and returns a BGR
image of the same size, so filters can be chained in any order.
"""

from __future__ import annotations

import cv2
import numpy as np


def _odd(k: int) -> int:
    """Gaussian kernels must have an odd size."""
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def grayscale(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def blur(img: np.ndarray, ksize: int = 15) -> np.ndarray:
    k = _odd(ksize)
    return cv2.GaussianBlur(img, (k, k), 0)


def edges(img: np.ndarray, low: int = 100, high: int = 200) -> np.ndarray:
    """Canny edge detection (white edges on black)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    result = cv2.Canny(gray, int(low), int(high))
    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)


def sharpen(img: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Unsharp mask: add back the difference between the image and its blur."""
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)


def sepia(img: np.ndarray) -> np.ndarray:
    # Matrix rows are B, G, R outputs for BGR input.
    kernel = np.array(
        [
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393],
        ],
        dtype=np.float32,
    )
    return np.clip(cv2.transform(img, kernel), 0, 255).astype(np.uint8)


def invert(img: np.ndarray) -> np.ndarray:
    return cv2.bitwise_not(img)


def brightness_contrast(img: np.ndarray, brightness: int = 0, contrast: float = 1.0) -> np.ndarray:
    """``contrast`` multiplies pixel values; ``brightness`` is added afterwards."""
    return cv2.convertScaleAbs(img, alpha=float(contrast), beta=float(brightness))


def pencil_sketch(img: np.ndarray) -> np.ndarray:
    """Colour-dodge blend of the grayscale image with its blurred negative."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
    sketch = cv2.divide(gray, 255 - blurred, scale=256)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


def cartoon(img: np.ndarray) -> np.ndarray:
    """Smooth colours with a bilateral filter and overlay bold edges."""
    smooth = cv2.bilateralFilter(img, d=9, sigmaColor=250, sigmaSpace=250)
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 7)
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize=9, C=2
    )
    return cv2.bitwise_and(smooth, smooth, mask=mask)


def warm(img: np.ndarray, strength: float = 0.3) -> np.ndarray:
    """Warm colour tone: boost red and reduce blue by ``strength`` (0 to 1)."""
    strength = float(np.clip(strength, 0.0, 1.0))
    out = img.astype(np.float32)
    out[:, :, 2] *= 1.0 + strength  # red channel (OpenCV order is B, G, R)
    out[:, :, 0] *= 1.0 - strength  # blue channel
    return np.clip(out, 0, 255).astype(np.uint8)


def rotate(img: np.ndarray, angle: float = 90.0) -> np.ndarray:
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
    return cv2.warpAffine(img, matrix, (w, h), borderValue=(0, 0, 0))


# name -> (function, default parameters). The parameter dict doubles as the
# list of options the CLI and web app expose for each filter.
FILTERS = {
    "grayscale": (grayscale, {}),
    "blur": (blur, {"ksize": 15}),
    "edges": (edges, {"low": 100, "high": 200}),
    "sharpen": (sharpen, {"amount": 1.0}),
    "sepia": (sepia, {}),
    "invert": (invert, {}),
    "brightness_contrast": (brightness_contrast, {"brightness": 0, "contrast": 1.0}),
    "pencil_sketch": (pencil_sketch, {}),
    "cartoon": (cartoon, {}),
    "warm": (warm, {"strength": 0.3}),
    "rotate": (rotate, {"angle": 90.0}),
}


def apply_filter(img: np.ndarray, name: str, **params) -> np.ndarray:
    """Apply a filter by name, e.g. ``apply_filter(img, "blur", ksize=21)``."""
    if name not in FILTERS:
        raise ValueError(f"Unknown filter '{name}'. Choose from: {', '.join(FILTERS)}")
    func, defaults = FILTERS[name]
    merged = {**defaults, **params}
    unknown = set(merged) - set(defaults)
    if unknown:
        raise ValueError(f"Filter '{name}' does not accept: {', '.join(sorted(unknown))}")
    return func(img, **merged)
