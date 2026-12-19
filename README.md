# Image Processing Studio

**Author:** Enugu Manasa  
**Location:** Bangalore, India

A small multimedia project built with **Python, OpenCV and Streamlit**. It applies image filters, detects faces (including a privacy blur mode), and shows how JPEG compression trades file size against quality. It has a web interface, a command-line tool and a live webcam mode.

![Face detection demo](docs/faces.jpg)

## Features

| Area | What it does |
|------|--------------|
| **Filters** | grayscale, Gaussian blur, Canny edge detection, sharpen (unsharp mask), sepia, invert, brightness/contrast, pencil sketch, cartoon, warm tone, rotate |
| **Face detection** | Haar-cascade detector with adjustable sensitivity, numbered boxes, and a **blur faces** privacy mode |
| **Compression lab** | Re-encodes an image at several JPEG qualities and reports file size, compression ratio and PSNR (quality in dB) |
| **Webcam** | Live face detection with snapshot saving and blur toggle |
| **Web app** | Upload an image or take a webcam photo, tweak settings with sliders, download the result |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### Web app

```bash
streamlit run app.py
```

### Command line

```bash
python cli.py filter samples/astronaut.jpg --name sepia --out sepia.jpg
python cli.py filter samples/astronaut.jpg --name blur --param ksize=31
python cli.py faces  samples/astronaut.jpg --out faces.jpg
python cli.py faces  samples/astronaut.jpg --blur --out private.jpg
python cli.py compress samples/astronaut.jpg --qualities 10 50 90 --save-dir out/
python cli.py webcam            # q = quit, s = save snapshot, b = blur faces
```

Example output of the compression lab:

```
 Quality  Size (KB)    Ratio  PSNR (dB)
---------------------------------------
      10       11.3    68.0x      27.14
      30       20.4    37.7x      31.23
      50       27.1    28.3x      33.04
      70       36.1    21.3x      34.84
      90       72.1    10.6x      38.91
```

### As a library

```python
import cv2
from imgproc import apply_filter, detect_faces, draw_faces

img = cv2.imread("samples/astronaut.jpg")
cartoon = apply_filter(img, "cartoon")
faces = detect_faces(img)             # [(x, y, w, h), ...]
cv2.imwrite("faces.jpg", draw_faces(img, faces))
```

## Project structure

```
image-processing-app/
├── app.py                 Streamlit web interface
├── cli.py                 Command-line interface
├── imgproc/
│   ├── filters.py         All image filters + a name -> function registry
│   ├── detection.py       Face detection, face blur, webcam loop
│   └── compression.py     JPEG quality comparison and PSNR
├── models/                Haar cascade model file used for face detection
├── samples/               Public-domain sample photo (NASA astronaut portrait)
├── tests/                 pytest suite
└── requirements.txt
```

## How it works

- **Gaussian blur** replaces each pixel with a weighted average of its neighbours, which smooths noise. The kernel size must be odd, so the code rounds even values up.
- **Canny edges** blur first to suppress noise, compute intensity gradients, then keep only strong, thin edges using two thresholds (low/high).
- **Sharpen (unsharp mask)** adds back the difference between the image and its blurred copy: `sharp = image * (1 + a) - blurred * a`.
- **Pencil sketch** divides the grayscale image by the inverted, blurred image (a "colour dodge" blend).
- **Haar cascades** slide a window over the image at multiple scales and run a chain of cheap rectangular-feature tests; a window that passes all stages is reported as a face. `scale_factor` controls how many scales are tried and `min_neighbors` controls how many overlapping hits are needed, so raising it gives fewer false positives.
- **JPEG compression** is lossy: lower quality discards more high-frequency detail. **PSNR** measures the damage: `10 * log10(255^2 / MSE)`. Above ~35 dB is hard to tell from the original; below ~28 dB artifacts are visible.

## Tests

```bash
python -m pytest -q
```

The suite checks that every filter preserves image shape and type, that invert is its own inverse, that blur reduces variance, that higher JPEG quality gives bigger files and higher PSNR, and that a real face (bundled with scikit-image) is detected and blurred correctly.

## Face detection model

OpenCV 4.x wheels include the Haar cascade file. OpenCV 5.x wheels do not, so this repo ships `models/haarcascade_frontalface_default.xml` (from the OpenCV project, Apache 2.0 / BSD-style licence) and the code finds it automatically.

## Ideas to extend it

- Swap Haar cascades for the DNN-based `cv2.FaceDetectorYN` for better accuracy on side views.
- Add video file input, not only webcam.
- Add histogram equalisation and colour-space (HSV) tools.
- Add WebP/PNG comparison to the compression lab.

## Credits

Sample image: NASA astronaut Eileen Collins (public domain), bundled with scikit-image.

## License

The code is released under the [MIT License](LICENSE). The bundled face-detection model (`models/`) is from the OpenCV project and keeps its own licence; the sample photo is in the public domain.
