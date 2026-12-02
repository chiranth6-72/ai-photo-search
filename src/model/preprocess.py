"""
preprocess.py
────────────────────────────────────────────
  Image preprocessing for CLIP, using only PIL + numpy.
  No PyTorch or torchvision required — this runs on the homelab.

  CLIP expects:
    - Resize to 224×224 (bicubic interpolation)
    - Center-crop to 224×224
    - Normalize with ImageNet stats:
        mean = [0.481, 0.456, 0.406]
        std  = [0.268, 0.274, 0.282]

  Usage:
      from preprocess import preprocess_image
      pixel_values = preprocess_image("photo.jpg")  # shape (1, 3, 224, 224)
──────────────────────────────────────────────────────────────────
"""

import numpy as np
from PIL import Image


# CLIP's normalization constants (ImageNet stats, same as HuggingFace processor)
_MEAN = np.array([0.481, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.268, 0.274, 0.282], dtype=np.float32)

_INPUT_SIZE = 224  # CLIP ViT-B/32 expects 224×224


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess an image for CLIP.

    Returns a numpy array of shape (1, 3, 224, 224) — ready for ONNX Runtime.
    """
    # 1. Load and convert to RGB
    img = Image.open(image_path).convert("RGB")

    # 2. Resize so the shorter side = 224, then center-crop
    #    This matches CLIP's preprocessing exactly.
    w, h = img.size
    scale = _INPUT_SIZE / min(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.BICUBIC)

    # Center crop to 224×224
    left = (new_w - _INPUT_SIZE) // 2
    top = (new_h - _INPUT_SIZE) // 2
    img = img.crop((left, top, left + _INPUT_SIZE, top + _INPUT_SIZE))

    # 3. Convert to numpy array, float32, [0, 1]
    arr = np.array(img, dtype=np.float32) / 255.0  # (224, 224, 3)

    # 4. Normalize with ImageNet stats
    arr = (arr - _MEAN) / _STD  # broadcasting over H, W

    # 5. CHW format: (3, 224, 224)
    arr = np.transpose(arr, (2, 0, 1))

    # 6. Add batch dimension: (1, 3, 224, 224)
    arr = np.expand_dims(arr, axis=0)

    return arr


def preprocess_from_array(img_array: np.ndarray) -> np.ndarray:
    """
    Preprocess an already-loaded image array (H, W, 3), uint8 [0, 255].
    Useful when reading from an HTTP response or database blob.
    """
    # Convert to PIL for consistent resize/crop, then back
    img = Image.fromarray(img_array.astype(np.uint8))
    w, h = img.size
    scale = _INPUT_SIZE / min(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - _INPUT_SIZE) // 2
    top = (new_h - _INPUT_SIZE) // 2
    img = img.crop((left, top, left + _INPUT_SIZE, top + _INPUT_SIZE))

    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)