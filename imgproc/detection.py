"""Face detection with OpenCV Haar cascades.

The cascade model file is located in this order:
1. ``cv2.data.haarcascades`` (shipped with OpenCV 4.x wheels)
2. ``models/`` next to this project (shipped with this repo)
3. downloaded once from the OpenCV GitHub repository into ``models/``
"""

from __future__ import annotations

import os
import urllib.request
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

CASCADE_NAME = "haarcascade_frontalface_default.xml"
CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/" + CASCADE_NAME
)
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def find_cascade_file() -> Path:
    builtin = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if builtin:
        candidate = Path(builtin) / CASCADE_NAME
        if candidate.is_file():
            return candidate

    local = MODELS_DIR / CASCADE_NAME
    if local.is_file():
        return local

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(CASCADE_URL, local)
    except OSError as exc:  # no internet, blocked, etc.
        raise FileNotFoundError(
            f"Could not find {CASCADE_NAME}. Download it from {CASCADE_URL} "
            f"and place it in {MODELS_DIR}."
        ) from exc
    return local


@lru_cache(maxsize=1)
def _classifier() -> cv2.CascadeClassifier:
    classifier = cv2.CascadeClassifier(str(find_cascade_file()))
    if classifier.empty():
        raise RuntimeError("Face cascade failed to load.")
    return classifier


def detect_faces(
    img: np.ndarray,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (30, 30),
) -> list[tuple[int, int, int, int]]:
    """Return a list of ``(x, y, w, h)`` boxes, one per detected face."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    found = _classifier().detectMultiScale(
        gray,
        scaleFactor=float(scale_factor),
        minNeighbors=int(min_neighbors),
        minSize=tuple(min_size),
    )
    return [tuple(int(v) for v in box) for box in found]


def draw_faces(
    img: np.ndarray,
    faces: list[tuple[int, int, int, int]],
    color: tuple[int, int, int] = (0, 200, 0),
    label: bool = True,
) -> np.ndarray:
    """Return a copy of ``img`` with a box (and numbered label) around each face."""
    out = img.copy()
    thickness = max(2, round(min(out.shape[:2]) / 200))
    for i, (x, y, w, h) in enumerate(faces, start=1):
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        if label:
            cv2.putText(
                out,
                f"Face {i}",
                (x, max(15, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.5, thickness / 3),
                color,
                max(1, thickness - 1),
                cv2.LINE_AA,
            )
    return out


def blur_faces(
    img: np.ndarray, faces: list[tuple[int, int, int, int]], strength: int = 51
) -> np.ndarray:
    """Privacy mode: heavily blur every face region."""
    out = img.copy()
    k = max(3, int(strength) | 1)
    for x, y, w, h in faces:
        roi = out[y : y + h, x : x + w]
        out[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def run_webcam(camera: int = 0, filter_name: str | None = None, save_dir: str = ".") -> None:
    """Live face detection from a webcam.

    Keys: ``q`` quit, ``s`` save snapshot, ``b`` toggle face blur.
    """
    from .filters import apply_filter  # local import avoids a circular import

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera}.")

    blur_mode = False
    snapshots = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if filter_name:
                frame = apply_filter(frame, filter_name)
            faces = detect_faces(frame)
            shown = blur_faces(frame, faces) if blur_mode else draw_faces(frame, faces)
            cv2.putText(
                shown,
                f"Faces: {len(faces)}   [q] quit  [s] save  [b] blur",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Face detection", shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                blur_mode = not blur_mode
            if key == ord("s"):
                snapshots += 1
                path = os.path.join(save_dir, f"snapshot_{snapshots}.png")
                cv2.imwrite(path, shown)
                print(f"Saved {path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
