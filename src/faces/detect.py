"""
detect.py
────────────────────────────────────────────
  Face detection using OpenCV's Haar Cascade classifier.
  No model download needed — the cascade model ships with OpenCV.

  For better accuracy, swap in a deep learning model later.
  For this side project, Haar cascade is lightweight, tiny memory
  footprint, and works well for front-facing faces in personal photos.

  Usage:
      python -m src.faces.detect --image photo.jpg
      python -m src.faces.detect --image group_photo.jpg --threshold 1.5
──────────────────────────────────────────────────────────────────
"""

import argparse
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


def detect_faces(
    image_path: str,
    threshold: float = 1.5,
) -> list[tuple[float, float, float, float, float]]:
    """
    Run face detection on an image using Haar cascade.

    Returns list of (x1, y1, x2, y2, confidence) in normalized
    coordinates [0, 1]. Multiply by (image_width, image_height)
    to get pixel coordinates.

    The threshold is OpenCV's `scaleFactor` — lower values (1.1)
    detect more faces but slower; higher values (1.5) are faster
    but may miss some faces.
    """
    # Load OpenCV's built-in Haar cascade for face detection
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # Read image as grayscale (Haar cascade works on intensity)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    orig_h, orig_w = gray.shape

    # Detect faces
    # scaleFactor: how much the image size is reduced at each scale
    # minNeighbors: minimum number of neighbor rectangles to keep a detection
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=threshold,
        minNeighbors=5,
        minSize=(30, 30),
    )

    detections = []
    for x, y, w, h in faces:
        # Convert to normalized (x1, y1, x2, y2, confidence)
        confidence = 1.0  # Haar cascade doesn't give confidence scores
        detections.append(
            (
                x / orig_w,
                y / orig_h,
                (x + w) / orig_w,
                (y + h) / orig_h,
                confidence,
            )
        )

    return detections


def draw_boxes(
    image_path: str,
    detections: list[tuple[float, float, float, float, float]],
    output_path: str = "output.jpg",
) -> None:
    """Draw detection boxes on the image and save."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)

    for x1, y1, x2, y2, conf in detections:
        px1, py1 = int(x1 * w), int(y1 * h)
        px2, py2 = int(x2 * w), int(y2 * h)

        draw.rectangle([px1, py1, px2, py2], outline=(0, 255, 0), width=2)

    img.save(output_path)
    print(f"[OK] Result saved: {output_path}")


# ── CLI entry point ─────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect faces using OpenCV Haar cascade"
    )
    parser.add_argument("--image", "-i", type=str, required=True)
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=1.5,
        help="OpenCV scaleFactor (1.1=slow/accurate, 1.5=fast)",
    )
    parser.add_argument("--output", "-o", type=str, default=None)
    args = parser.parse_args()

    if not Path(args.image).is_file():
        print(f"[!] Image not found: {args.image}")
        sys.exit(1)

    print(f"[*] Detecting faces in: {args.image}")
    faces = detect_faces(args.image, threshold=args.threshold)

    if not faces:
        print("[*] No faces detected.")
        return

    print(f"[OK] Detected {len(faces)} face(s):")
    for i, (x1, y1, x2, y2, _) in enumerate(faces):
        width = (x2 - x1) * 100
        height = (y2 - y1) * 100
        print(
            f"    Face {i + 1}: ({x1:.2f}, {y1:.2f})->({x2:.2f}, {y2:.2f})  "
            f"size={width:.0f}% x {height:.0f}%"
        )

    output_path = args.output or f"detected_{Path(args.image).stem}.jpg"
    draw_boxes(args.image, faces, output_path)


if __name__ == "__main__":
    main()
