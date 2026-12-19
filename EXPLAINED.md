# Image Processing Studio: file-by-file explanation

Read this after you have run the project once. Each section says what a file does, how it works, and what you can say about it in an interview.

## The big picture

```
image file  ->  cv2.imread  ->  NumPy array (height x width x 3, BGR)
                                   |
        filters.py / detection.py / compression.py   (functions that take an array and return an array)
                                   |
        cli.py (terminal)   or   app.py (web page)   ->  cv2.imwrite / display
```

An image is just a 3D NumPy array of numbers from 0 to 255. Every feature in this project is a function that takes that array and returns a new one. The two "front ends" (`cli.py` and `app.py`) only handle input and output; all real work is in the `imgproc/` package. Keeping logic separate from the interface is the main design idea.

**Why BGR, not RGB?** OpenCV loads colour channels in the order Blue, Green, Red. Streamlit displays RGB, so `app.py` converts with `cv2.cvtColor(..., COLOR_BGR2RGB)` before showing an image.

---

## `imgproc/filters.py` - the filters

- **Every filter returns a 3-channel image of the same size.** Even grayscale and edges are converted back to 3 channels, so any filter can be chained after any other.
- **`FILTERS` dictionary:** maps a name (`"blur"`) to `(function, default_parameters)`. This is a *registry*. Adding a filter means writing one function and adding one line; the CLI and tests pick it up automatically.
- **`apply_filter(img, name, **params)`:** looks up the filter, merges your parameters with the defaults, and raises a clear error for an unknown name or an unexpected parameter.
- **`_odd(k)`:** Gaussian kernels must have an odd size, so even numbers are bumped up by one.

How each filter works:

| Filter | Idea |
|--------|------|
| grayscale | Convert to one channel (brightness only), then back to 3 channels |
| blur | Gaussian blur: each pixel becomes a weighted average of its neighbours |
| edges | Grayscale, blur to remove noise, then Canny edge detection with a low and high threshold |
| sharpen | Unsharp mask: `image * (1 + amount) - blurred * amount` exaggerates fine detail |
| sepia | Multiply each pixel's colours by a fixed 3x3 matrix to get a brown tone |
| invert | `255 - pixel` for every value |
| brightness_contrast | `pixel * contrast + brightness`, clipped to 0-255 |
| pencil_sketch | Divide the gray image by the blurred inverted image (a "colour dodge" blend) |
| cartoon | Smooth colours with a bilateral filter and overlay bold black edges |
| **warm (my addition)** | Multiply the red channel by `1 + strength` and the blue channel by `1 - strength`, then clip to 0-255 |
| rotate | Rotation matrix applied with `warpAffine`, around the image centre |

**About the `warm` filter I added:** it converts to float first, because multiplying a uint8 (0-255) value could overflow. After multiplying it uses `np.clip` to keep values in 0-255 and converts back. `strength=0` returns the original image, which the test checks.

## `imgproc/detection.py` - face detection

- **Haar cascade:** a classifier made of many simple tests (comparing the brightness of rectangular regions, like "eyes are darker than cheeks"). A window slides over the image at several sizes; if it passes every test stage, it is reported as a face.
- **`find_cascade_file()`:** looks for the model file in three places (OpenCV's own folder, the local `models/` folder, then a download), so the project works across OpenCV versions.
- **`@lru_cache` on `_classifier()`:** loads the model once and reuses it, because loading is slow and the webcam calls detection many times a second.
- **`detect_faces`:** converts to gray, applies `equalizeHist` (evens out lighting), then `detectMultiScale`.
  - `scale_factor`: how much the window grows each pass. Smaller means slower but more thorough.
  - `min_neighbors`: how many overlapping detections are needed to accept a face. Higher means fewer false alarms but may miss real faces.
- **`draw_faces`:** draws numbered boxes on a *copy* of the image, so the original is never changed.
- **`blur_faces`:** blurs only the face rectangles, which is a privacy feature.
- **`run_webcam`:** a loop that reads frames, detects faces, and shows them until you press `q`.

**Known limitation to mention honestly:** Haar cascades work best on front-facing faces in good light. For side views or poor light, a deep-learning detector (such as OpenCV's `FaceDetectorYN`) is better.

## `imgproc/compression.py` - JPEG experiments

- **`jpeg_roundtrip`:** compress the image to JPEG in memory (`imencode`) and decode it back (`imdecode`), so we see exactly what the viewer would see.
- **`psnr`:** peak signal-to-noise ratio. It measures how different two images are: `10 * log10(255^2 / MSE)`, where MSE is the average squared pixel difference. Higher means closer to the original. Identical images give infinity.
- **`compare_jpeg_quality`:** repeats this for several quality settings and reports file size, compression ratio and PSNR.
- **Why lower quality gives smaller files:** JPEG is *lossy*. It throws away fine detail that eyes notice least, and lower quality throws away more.

## `imgproc/__init__.py`

Re-exports the main functions, so you can write `from imgproc import apply_filter`.

## `cli.py` - the command-line front end

Uses `argparse` with four sub-commands: `filter`, `faces`, `compress`, `webcam`. It loads the image, calls the matching function from `imgproc`, and saves the result. It prints clear errors (for example, if the file can't be read) instead of long tracebacks.

## `app.py` - the Streamlit web app

Streamlit re-runs the whole script from top to bottom whenever you touch a widget. So the flow is: read the sidebar choices, load the image, run the chosen tool, show the result. Very large photos are shrunk to 1600 pixels so the page stays fast.

## `tests/test_imgproc.py`

22 automated tests, including:
- Every filter keeps the image's shape and data type (this one test runs once per filter).
- Inverting twice gives back the original.
- Blur lowers the variance of pixel values.
- Higher JPEG quality gives bigger files and higher PSNR.
- A real face (the astronaut photo) is found, boxed and blurred.

Run them with `python -m pytest -q`.

## Other files

| File | Purpose |
|------|---------|
| `requirements.txt` | The Python packages to install |
| `models/` | The face-detection model file |
| `samples/` | A public-domain test photo |
| `docs/` | Screenshots used in the README |
| `.gitignore` | Tells git to skip `.venv`, caches and snapshots |
| `LICENSE` | MIT license with your name |

---

## Likely interview questions

1. **Why separate `imgproc/` from `cli.py` and `app.py`?** So the same logic is reused by both interfaces and can be tested without a screen.
2. **Why a dictionary of filters?** Adding a filter is one function plus one line, and the CLI, web app and tests can all loop over it.
3. **Why blur before detecting edges?** Noise looks like many tiny edges. Blurring first leaves only the real ones.
4. **What does `min_neighbors` do?** It trades false positives against missed faces.
5. **How do you measure compression quality?** PSNR for a number, but numbers can disagree with how an image looks, so you also compare visually.
6. **What would you improve?** A deep-learning face detector, video file support, and speed for large images.
7. **What did you add yourself?** The `warm` filter: explain float conversion, clipping, and the test for `strength=0`.
