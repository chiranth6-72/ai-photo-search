"""
inference.py
────────────────────────────────────────────
  Run CLIP inference using ONNX Runtime.
  This is the production path — no PyTorch needed.

  Pipeline:
      1. Preprocess image (PIL + numpy) → pixel_values  (1, 3, 224, 224)
      2. ONNX Runtime → pooler_output                   (1, 768)
      3. Apply visual_projection weights                (1, 512)
      4. L2-normalize                                    (1, 512)

  Usage:
      python src/model/inference.py --image photo.jpg
      python src/model/inference.py --image photo.jpg --model models/clip_vision_int8.onnx
      python src/model/inference.py --image photo.jpg --compare   (needs PyTorch)

  Dependencies: onnxruntime, numpy, Pillow
──────────────────────────────────────────────────────────────────
"""

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.model.preprocess import preprocess_image


_DEFAULT_MODEL = Path("models/clip_vision_int8.onnx")
_DEFAULT_PROJ = Path("models/visual_projection.npy")


def load_model(model_path: str) -> ort.InferenceSession:
    """Load an ONNX model for CPU inference."""
    return ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"],
    )


def load_projection_weights(path: str) -> np.ndarray:
    """Load the visual_projection weights (512×768) from .npy file."""
    return np.load(path)


def run_encoder(
    session: ort.InferenceSession, pixel_values: np.ndarray
) -> np.ndarray:
    """Run the vision encoder → returns pooler_output (1, 768)."""
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: pixel_values})[0]


def apply_projection(
    pooler_output: np.ndarray, proj_weights: np.ndarray
) -> np.ndarray:
    """
    Project 768-d pooler_output → 512-d shared embedding space,
    then L2-normalize to unit length.

    This is equivalent to doing:
        projected = visual_projection(pooler_output)
        embedding = projected / ||projected||₂
    in numpy instead of inside the ONNX graph.
    """
    # MatMul: (batch, 768) @ (768, 512) → (batch, 512)
    projected = pooler_output @ proj_weights.T

    # L2 normalize
    norm = np.linalg.norm(projected, axis=-1, keepdims=True)
    return projected / norm


def full_pipeline(
    session: ort.InferenceSession,
    proj_weights: np.ndarray,
    image_path: str,
) -> np.ndarray:
    """Run the full pipeline: preprocess → encode → project → normalize."""
    pixel_values = preprocess_image(image_path)
    pooler_out = run_encoder(session, pixel_values)
    return apply_projection(pooler_out, proj_weights)


def compare_with_pytorch(
    onnx_embedding: np.ndarray,
    image_path: str,
) -> None:
    """
    Compare ONNX output with PyTorch reference.
    This checks that the export + quantization preserved quality.
    """
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError:
        print("[ ] PyTorch not available — skipping comparison")
        return

    print("[*] Comparing with PyTorch reference ...")

    # Reference: PyTorch full pipeline
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    from PIL import Image
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        vision_out = model.vision_model(**inputs)
        pooled = vision_out.pooler_output
        projected = model.visual_projection(pooled)
        pt_embedding = (projected / projected.norm(dim=-1, keepdim=True)).numpy()

    # Compare
    onnx_emb = onnx_embedding.flatten()
    pt_emb = pt_embedding.flatten()

    cos_sim = np.dot(onnx_emb, pt_emb) / (
        np.linalg.norm(onnx_emb) * np.linalg.norm(pt_emb)
    )
    max_diff = np.max(np.abs(onnx_emb - pt_emb))

    print(f"  Cosine similarity:  {cos_sim:.8f}")
    print(f"  Max element diff:   {max_diff:.8f}")
    print(f"  Embedding dim:      {len(onnx_emb)}")
    if cos_sim > 0.999:
        print(f"  [OK] ONNX matches PyTorch (quality preserved)")
    elif cos_sim > 0.99:
        print(f"  [~] Minor difference (acceptable for quantized model)")
    else:
        print(f"  [!] Significant difference — check the export")


def print_embedding_info(embedding: np.ndarray, label: str = "") -> None:
    """Pretty-print embedding stats."""
    dim = embedding.shape[-1]
    norm = np.linalg.norm(embedding)
    first_10 = embedding.flatten()[:10].tolist()

    sep = "-" * 50
    print(f"\n{sep}")
    print(f"Embedding{('  ' + label) if label else ''}")
    print(f"{sep}")
    print(f"  Dimensions:   {dim}")
    print(f"  L2 norm:      {norm:.6f}  (should be ~ 1.0)")
    print(f"  Min:          {embedding.min():.6f}")
    print(f"  Max:          {embedding.max():.6f}")
    print(f"  First 10:     {[f'{v:.4f}' for v in first_10]}")
    print(f"{sep}\n")


# ── Entry point ─────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CLIP ONNX inference on an image"
    )
    parser.add_argument("--image", "-i", type=str, required=True)
    parser.add_argument("--model", type=str, default=str(_DEFAULT_MODEL))
    parser.add_argument("--projection", type=str, default=str(_DEFAULT_PROJ))
    parser.add_argument(
        "--compare", action="store_true",
        help="Compare with PyTorch (needs torch + transformers)",
    )
    args = parser.parse_args()

    # Validate files
    for name, path in [("Image", args.image), ("Model", args.model),
                        ("Projection", args.projection)]:
        if not Path(path).is_file():
            print(f"[!] {name} not found: {path}")
            return

    # Load
    model_size = Path(args.model).stat().st_size / 1_000_000
    print(f"[*] Model: {args.model}  ({model_size:.0f} MB)")
    session = load_model(args.model)
    proj_weights = load_projection_weights(args.projection)
    print(f"[*] Projection: {args.projection}  ({list(proj_weights.shape)})")

    # Run full pipeline
    print(f"[*] Processing: {args.image}")
    t0 = time.time()
    embedding = full_pipeline(session, proj_weights, args.image)
    elapsed = time.time() - t0
    print(f"\n    Total time:  {elapsed * 1000:.0f} ms")

    print_embedding_info(embedding, f"({Path(args.model).name})")

    # Quality comparison
    if args.compare:
        compare_with_pytorch(embedding, args.image)


if __name__ == "__main__":
    main()