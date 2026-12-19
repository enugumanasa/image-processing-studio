"""Streamlit web UI for the image processing toolkit.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from imgproc.compression import compare_jpeg_quality
from imgproc.detection import blur_faces, detect_faces, draw_faces
from imgproc.filters import apply_filter

st.set_page_config(page_title="Image Processing Studio", page_icon="🖼️", layout="wide")
st.title("🖼️ Image Processing Studio")
st.caption("Filters, face detection and JPEG compression - built with OpenCV and Streamlit.")


def to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def load_uploaded(file) -> np.ndarray | None:
    data = np.frombuffer(file.getvalue(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---- Input ---------------------------------------------------------------
source = st.sidebar.radio("Image source", ["Upload a file", "Use webcam photo"])
uploaded = (
    st.sidebar.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if source == "Upload a file"
    else st.sidebar.camera_input("Take a picture")
)

mode = st.sidebar.selectbox("Tool", ["Filters", "Face detection", "Compression"])

if uploaded is None:
    st.info("Upload an image (or take a webcam photo) from the sidebar to get started.")
    st.stop()

image = load_uploaded(uploaded)
if image is None:
    st.error("That file could not be read as an image.")
    st.stop()

# Keep the interface responsive on very large photos.
MAX_SIDE = 1600
h, w = image.shape[:2]
if max(h, w) > MAX_SIDE:
    scale = MAX_SIDE / max(h, w)
    image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    st.sidebar.caption(f"Image resized to fit {MAX_SIDE}px for speed.")

left, right = st.columns(2)
left.subheader("Original")
left.image(to_rgb(image), width="stretch")

# ---- Tools ---------------------------------------------------------------
if mode == "Filters":
    name = st.sidebar.selectbox(
        "Filter",
        [
            "grayscale",
            "blur",
            "edges",
            "sharpen",
            "sepia",
            "invert",
            "brightness_contrast",
            "pencil_sketch",
            "cartoon",
            "warm",
            "rotate",
        ],
    )
    params: dict = {}
    if name == "blur":
        params["ksize"] = st.sidebar.slider("Kernel size", 1, 99, 15, step=2)
    elif name == "edges":
        params["low"] = st.sidebar.slider("Low threshold", 0, 255, 100)
        params["high"] = st.sidebar.slider("High threshold", 0, 255, 200)
    elif name == "sharpen":
        params["amount"] = st.sidebar.slider("Amount", 0.0, 3.0, 1.0, step=0.1)
    elif name == "brightness_contrast":
        params["brightness"] = st.sidebar.slider("Brightness", -100, 100, 0)
        params["contrast"] = st.sidebar.slider("Contrast", 0.5, 3.0, 1.0, step=0.1)
    elif name == "warm":
        params["strength"] = st.sidebar.slider("Strength", 0.0, 1.0, 0.3, step=0.05)
    elif name == "rotate":
        params["angle"] = st.sidebar.slider("Angle", -180, 180, 90)

    result = apply_filter(image, name, **params)
    right.subheader(f"Result: {name}")
    right.image(to_rgb(result), width="stretch")
    right.download_button("Download result", to_png_bytes(result), f"{name}.png", "image/png")

elif mode == "Face detection":
    scale_factor = st.sidebar.slider("Scale factor", 1.05, 1.5, 1.1, step=0.05)
    min_neighbors = st.sidebar.slider("Min neighbors (higher = stricter)", 1, 10, 5)
    privacy = st.sidebar.checkbox("Blur faces (privacy mode)")

    faces = detect_faces(image, scale_factor, min_neighbors)
    result = blur_faces(image, faces) if privacy else draw_faces(image, faces)
    right.subheader(f"Detected {len(faces)} face(s)")
    right.image(to_rgb(result), width="stretch")
    right.download_button("Download result", to_png_bytes(result), "faces.png", "image/png")
    if faces:
        st.table(
            [{"face": i, "x": x, "y": y, "width": w_, "height": h_}
             for i, (x, y, w_, h_) in enumerate(faces, start=1)]
        )

else:  # Compression
    qualities = st.sidebar.multiselect(
        "JPEG qualities to compare", [5, 10, 20, 30, 50, 70, 85, 90, 95], default=[10, 30, 50, 70, 90]
    ) or [50]
    results = compare_jpeg_quality(image, tuple(sorted(qualities)))

    st.subheader("Quality vs. size")
    st.table(
        [
            {
                "JPEG quality": r["quality"],
                "Size (KB)": round(r["size_bytes"] / 1024, 1),
                "Compression ratio": f"{r['ratio']:.1f}x",
                "PSNR (dB)": "identical" if r["psnr_db"] == float("inf") else round(r["psnr_db"], 2),
            }
            for r in results
        ]
    )
    st.bar_chart({f"q{r['quality']}": r["size_bytes"] / 1024 for r in results}, y_label="KB")

    pick = st.sidebar.select_slider("Preview quality", [r["quality"] for r in results])
    chosen = next(r for r in results if r["quality"] == pick)
    right.subheader(f"JPEG quality {pick}")
    right.image(to_rgb(chosen["image"]), width="stretch")
