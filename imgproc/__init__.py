"""imgproc - a small image processing toolkit built on OpenCV.

Author: Enugu Manasa
"""

from .compression import compare_jpeg_quality, psnr
from .detection import blur_faces, detect_faces, draw_faces
from .filters import FILTERS, apply_filter

__all__ = [
    "FILTERS",
    "apply_filter",
    "detect_faces",
    "draw_faces",
    "blur_faces",
    "compare_jpeg_quality",
    "psnr",
]
