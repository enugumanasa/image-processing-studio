"""JPEG compression experiments: quality vs. file size vs. visual fidelity."""

from __future__ import annotations

import cv2
import numpy as np


def psnr(original: np.ndarray, other: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB (higher = closer to the original).

    Returns ``inf`` for identical images.
    """
    mse = float(np.mean((original.astype(np.float64) - other.astype(np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10((255.0**2) / mse)


def jpeg_roundtrip(img: np.ndarray, quality: int) -> tuple[np.ndarray, int]:
    """Encode to JPEG at ``quality`` (1-100) and decode again.

    Returns the decoded image and the compressed size in bytes.
    """
    ok, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR), int(buffer.size)


def compare_jpeg_quality(
    img: np.ndarray, qualities: tuple[int, ...] = (10, 30, 50, 70, 90)
) -> list[dict]:
    """Compress ``img`` at several qualities and report the trade-off.

    Each result has: quality, size_bytes, ratio (vs. raw pixels), psnr_db, image.
    """
    raw_bytes = img.size  # uint8 pixels: 1 byte each
    results = []
    for q in qualities:
        decoded, size = jpeg_roundtrip(img, q)
        results.append(
            {
                "quality": int(q),
                "size_bytes": size,
                "ratio": raw_bytes / size,
                "psnr_db": psnr(img, decoded),
                "image": decoded,
            }
        )
    return results


def format_table(results: list[dict]) -> str:
    """Plain-text table for the CLI."""
    lines = [f"{'Quality':>8} {'Size (KB)':>10} {'Ratio':>8} {'PSNR (dB)':>10}"]
    lines.append("-" * len(lines[0]))
    for r in results:
        lines.append(
            f"{r['quality']:>8} {r['size_bytes'] / 1024:>10.1f} "
            f"{r['ratio']:>7.1f}x {r['psnr_db']:>10.2f}"
        )
    return "\n".join(lines)
