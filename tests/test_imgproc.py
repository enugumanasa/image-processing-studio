"""Tests for the imgproc package. Run with:  python -m pytest -q"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imgproc import FILTERS, apply_filter, compare_jpeg_quality, detect_faces, psnr
from imgproc.detection import blur_faces, draw_faces


@pytest.fixture
def image():
    """Synthetic 120x160 colour image with a gradient and a few shapes."""
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(0, 255, 160, dtype=np.uint8)
    cv2.circle(img, (80, 60), 30, (0, 200, 255), -1)
    cv2.rectangle(img, (10, 10), (50, 40), (255, 255, 255), 2)
    return img


@pytest.mark.parametrize("name", sorted(FILTERS))
def test_every_filter_keeps_shape_and_dtype(image, name):
    out = apply_filter(image, name)
    assert out.shape == image.shape
    assert out.dtype == np.uint8


def test_grayscale_channels_equal(image):
    out = apply_filter(image, "grayscale")
    assert np.array_equal(out[:, :, 0], out[:, :, 1])
    assert np.array_equal(out[:, :, 1], out[:, :, 2])


def test_warm_boosts_red_and_cuts_blue(image):
    out = apply_filter(image, "warm", strength=0.3)
    assert out[:, :, 2].mean() >= image[:, :, 2].mean()  # red up (or capped at 255)
    assert out[:, :, 0].mean() < image[:, :, 0].mean()  # blue down
    assert np.array_equal(apply_filter(image, "warm", strength=0.0), image)  # 0 = no change


def test_invert_twice_is_identity(image):
    assert np.array_equal(apply_filter(apply_filter(image, "invert"), "invert"), image)


def test_blur_reduces_variance(image):
    assert apply_filter(image, "blur", ksize=21).var() < image.var()


def test_even_kernel_is_accepted(image):
    assert apply_filter(image, "blur", ksize=10).shape == image.shape


def test_edges_are_binary(image):
    out = apply_filter(image, "edges")
    assert set(np.unique(out)) <= {0, 255}


def test_unknown_filter_and_param_rejected(image):
    with pytest.raises(ValueError):
        apply_filter(image, "nope")
    with pytest.raises(ValueError):
        apply_filter(image, "blur", bogus=1)


def test_compression_tradeoff(image):
    results = compare_jpeg_quality(image, (10, 50, 95))
    sizes = [r["size_bytes"] for r in results]
    scores = [r["psnr_db"] for r in results]
    assert sizes == sorted(sizes)  # higher quality -> bigger file
    assert scores == sorted(scores)  # higher quality -> closer to original


def test_psnr_identical_is_inf(image):
    assert psnr(image, image) == float("inf")


def test_detect_on_blank_image_finds_nothing():
    blank = np.full((200, 200, 3), 128, dtype=np.uint8)
    assert detect_faces(blank) == []


def test_real_face_is_detected():
    skimage_data = pytest.importorskip("skimage.data")
    rgb = skimage_data.astronaut()  # public-domain NASA portrait bundled with scikit-image
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    faces = detect_faces(bgr)
    assert len(faces) >= 1
    assert draw_faces(bgr, faces).shape == bgr.shape
    x, y, w, h = faces[0]
    assert blur_faces(bgr, faces)[y : y + h, x : x + w].var() < bgr[y : y + h, x : x + w].var()
