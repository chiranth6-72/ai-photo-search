"""
hello_embedding.py
────────────────────────────────────────────
  First piece of working code for ai-photo-search.
  Takes a photo, runs it through a CLIP vision encoder,
  and prints the embedding vector.

  Usage:
      python hello_embedding.py --image path/to/photo.jpg

  What you'll learn:
      - Loading a pre-trained vision transformer (CLIP)
      - Image preprocessing (resize, center-crop, normalize)
      - Running inference without a GPU
      - Reading an embedding vector

  Why CLIP?
      CLIP (Contrastive Language-Image Pre-training) maps images and
      text into the same vector space. This means "dog on a beach"
      (text) and a photo of a dog on a beach (image) produce vectors
      that are close together — the foundation of semantic search.
──────────────────────────────────────────────────────────────────
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


# ── Model loading (cached after first download) ──────────────────
# We use the "base" variant (ViT-B/32) which has 63M params.
# That's ~340MB on disk. Later tickets will explore lighter models
# like MobileCLIP (6M params), but for learning, this is the standard.

_MODEL_NAME = "openai/clip-vit-base-patch32"


def load_model(device: str = "cpu") -> tuple[CLIPModel, CLIPProcessor]:
    """Download (or load from cache) the CLIP model + processor."""
    print(f"[*] Loading CLIP model: {_MODEL_NAME}")
    print(f"[*] Device: {device}")

    model = CLIPModel.from_pretrained(_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(_MODEL_NAME)

    model.to(device)
    model.eval()  # ← switch to inference mode (disables dropout etc.)

    return model, processor


def load_image(path: str) -> Image.Image:
    """Open an image file and return a PIL Image in RGB."""
    img = Image.open(path).convert("RGB")
    print(f"[*] Loaded image: {path}  ({img.size[0]}×{img.size[1]}px)")
    return img


def get_image_embedding(
    model: CLIPModel,
    processor: CLIPProcessor,
    image: Image.Image,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Run the image through CLIP's vision encoder.

    Steps (all handled by the processor + model):
      1. Resize to 224×224 (CLIP's expected input size)
      2. Center-crop to 224×224
      3. Convert to tensor and normalize with ImageNet stats
         (mean=[0.481, 0.456, 0.406], std=[0.268, 0.274, 0.282])
      4. Run through ViT transformer → get [CLS] token embedding
      5. L2-normalize the embedding (unit vector)

    Returns a 1-D tensor of shape (768,) — a 768-dimensional vector.
    (CLIP ViT-B/32 uses 768-d embeddings; some variants use 512.)
    """
    # Processor handles resize, crop, tensor conversion, normalization
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():  # ← no gradients needed for inference
        # CLIPModel.vision_model returns the raw vision encoder output.
        # pooler_output is the [CLS] token embedding after the final layer.
        vision_output = model.vision_model(**inputs)
        embedding = vision_output.pooler_output  # shape: (1, 768) for ViT-B/32
        # pooler_output comes from the [CLS] token after the final transformer layer,
        # followed by a projection layer that maps from 768 → 768 (no size change here).

    # L2-normalize so the vector has unit length.
    # This makes cosine similarity = dot product, which is faster.
    embedding = embedding / embedding.norm(dim=-1, keepdim=True)

    return embedding.squeeze(0)  # remove batch dimension → shape (768,)


def print_embedding_info(embedding: torch.Tensor) -> None:
    """Pretty-print the embedding vector for human inspection."""
    dim = embedding.shape[0]
    norm = embedding.norm().item()
    first_10 = embedding[:10].tolist()

    sep = "-" * 60
    print(f"\n{sep}")
    print(f"Embedding vector")
    print(f"{sep}")
    print(f"  Dimensions:   {dim}")
    print(f"  L2 norm:      {norm:.6f}  (should be ~ 1.0 after normalization)")
    print(f"  Min value:    {embedding.min().item():.6f}")
    print(f"  Max value:    {embedding.max().item():.6f}")
    print(f"  First 10 dims: {[f'{v:.4f}' for v in first_10]}")
    print(f"{sep}\n")


# ── CLI entry point ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a CLIP embedding for an image."
    )
    parser.add_argument(
        "--image",
        "-i",
        type=str,
        required=True,
        help="Path to the image file (JPEG, PNG, etc.)",
    )
    args = parser.parse_args()

    image_path = args.image

    # Validate the file exists
    if not Path(image_path).is_file():
        print(f"[!] File not found: {image_path}")
        sys.exit(1)

    # Pipeline
    model, processor = load_model()
    image = load_image(image_path)
    embedding = get_image_embedding(model, processor, image)
    print_embedding_info(embedding)


if __name__ == "__main__":
    main()