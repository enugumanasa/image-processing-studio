#!/usr/bin/env python3
"""Command-line interface for the image processing toolkit.

Examples
--------
    python cli.py filter photo.jpg --name sepia --out sepia.jpg
    python cli.py filter photo.jpg --name blur --param ksize=31
    python cli.py faces group.jpg --out faces.jpg
    python cli.py faces group.jpg --blur --out private.jpg
    python cli.py compress photo.jpg --qualities 10 50 90 --save-dir out/
    python cli.py webcam
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from imgproc.compression import compare_jpeg_quality, format_table
from imgproc.detection import blur_faces, detect_faces, draw_faces, run_webcam
from imgproc.filters import FILTERS, apply_filter


def load_image(path: str):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Error: cannot read image '{path}'.")
    return img


def default_out(path: str, suffix: str) -> str:
    p = Path(path)
    return str(p.with_name(f"{p.stem}_{suffix}{p.suffix or '.png'}"))


def parse_params(pairs: list[str]) -> dict:
    params = {}
    for pair in pairs or []:
        if "=" not in pair:
            sys.exit(f"Error: --param expects key=value, got '{pair}'.")
        key, value = pair.split("=", 1)
        try:
            params[key] = float(value) if "." in value else int(value)
        except ValueError:
            sys.exit(f"Error: value for '{key}' must be a number, got '{value}'.")
    return params


def cmd_filter(args) -> None:
    img = load_image(args.image)
    try:
        result = apply_filter(img, args.name, **parse_params(args.param))
    except (ValueError, TypeError) as exc:
        sys.exit(f"Error: {exc}")
    out = args.out or default_out(args.image, args.name)
    cv2.imwrite(out, result)
    print(f"Saved {out}")


def cmd_faces(args) -> None:
    img = load_image(args.image)
    faces = detect_faces(img, args.scale_factor, args.min_neighbors)
    print(f"Detected {len(faces)} face(s)")
    for i, (x, y, w, h) in enumerate(faces, start=1):
        print(f"  Face {i}: x={x} y={y} w={w} h={h}")
    result = blur_faces(img, faces) if args.blur else draw_faces(img, faces)
    out = args.out or default_out(args.image, "faces")
    cv2.imwrite(out, result)
    print(f"Saved {out}")


def cmd_compress(args) -> None:
    img = load_image(args.image)
    results = compare_jpeg_quality(img, tuple(args.qualities))
    print(format_table(results))
    if args.save_dir:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in results:
            path = out_dir / f"{Path(args.image).stem}_q{r['quality']}.jpg"
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, r["quality"]])
        print(f"Saved {len(results)} compressed copies to {out_dir}/")


def cmd_webcam(args) -> None:
    try:
        run_webcam(args.camera, args.filter)
    except RuntimeError as exc:
        sys.exit(f"Error: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Image processing toolkit (OpenCV).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("filter", help="apply a filter to an image")
    p.add_argument("image")
    p.add_argument("--name", required=True, choices=sorted(FILTERS))
    p.add_argument("--param", action="append", metavar="KEY=VALUE", help="filter option")
    p.add_argument("--out")
    p.set_defaults(func=cmd_filter)

    p = sub.add_parser("faces", help="detect faces in an image")
    p.add_argument("image")
    p.add_argument("--blur", action="store_true", help="blur faces instead of boxing them")
    p.add_argument("--scale-factor", type=float, default=1.1)
    p.add_argument("--min-neighbors", type=int, default=5)
    p.add_argument("--out")
    p.set_defaults(func=cmd_faces)

    p = sub.add_parser("compress", help="compare JPEG quality levels")
    p.add_argument("image")
    p.add_argument("--qualities", type=int, nargs="+", default=[10, 30, 50, 70, 90])
    p.add_argument("--save-dir")
    p.set_defaults(func=cmd_compress)

    p = sub.add_parser("webcam", help="live face detection from a webcam")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--filter", choices=sorted(FILTERS))
    p.set_defaults(func=cmd_webcam)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
