"""
inference.py
────────────────────────────────────────────
  Run CLIP inference using ONNX Runtime.
  This is the production inference path — no PyTorch needed.

  Usage:
      python inference.py --image photo.jpg
      python inference.py --image photo.jpg --model models/clip_vision_int8.onnx

  This script depends only on:
      - onnxruntime  (~20 MB)
      - numpy
      - Pillow

  It can run on the homelab.
──────────────────────────────────────────────────────────────────
"""

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from preprocess import preprocess_image


_DEFAULT_MODEL = Path("models/clip_vision_int8.onnx")


def load_model(model_path: str) -> ort.InferenceSession:
    """Load an ONNX model and return an inference session."""
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    # CPUExecutionProvider — no GPU, no CUDA, no special hardware needed
    session = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"],
    )
    return session


def run_inference(session: ort.InferenceSession, pixel_values: np.ndarray) -> np.ndarray:
    """Run ONNX model and return the embedding vector."""
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: pixel_values})
    return outputs[0]  # shape (1, 768) — already L2-normalized


def compare_with_pytorch(
    onnx_embedding: np.ndarray,
    image_path: str,
) -> None:
    """
    Optional: compare ONNX output with PyTorch output.
    Only works on machines with PyTorch installed.
    """
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError:
        print("[ ] PyTorch not available — skipping quality comparison")
        return

    print("[*] Comparing with PyTorch output ...")

    # Run PyTorch inference
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        vision_out = model.vision_model(**inputs)
        pooled = vision_out.pooler_output
        projected = model.visual_projection(pooled)
        pt_embedding = projected / projected.norm(dim=-1, keepdim=True)

    pt_emb = pt_embedding.squeeze(0).numpy()
    onnx_emb = onnx_embedding.squeeze()

    # Cosine similarity between the two
    cos_sim = np.dot(pt_emb, onnx_emb) / (
        np.linalg.norm(pt_emb) * np.linalg.norm(onnx_emb)
    )
    max_diff = np.max(np.abs(pt_emb - onnx_emb))

    print(f"  Cosine similarity:  {cos_sim:.6f}")
    print(f"  Max element diff:   {max_diff:.6f}")
    if cos_sim > 0.999:
        print(f"  [✓] ONNX output matches PyTorch (quality preserved)")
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
    parser.add_argument(
        "--model", "-m", type=str, default=str(_DEFAULT_MODEL)
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Compare with PyTorch output (needs PyTorch installed)",
    )
    args = parser.parse_args()

    # Validate inputs
    if not Path(args.image).is_file():
        print(f"[!] Image not found: {args.image}")
        return
    if not Path(args.model).is_file():
        print(f"[!] Model not found: {args.model}")
        print("    Run these steps first:")
        print("      1. python src/model/export_onnx.py")
        print("      2. python src/model/quantize.py")
        return

    # Load model
    print(f"[*] Loading model: {args.model}")
    model_size = Path(args.model).stat().st_size / 1_000_000
    print(f"    Model size: {model_size:.0f} MB")

    session = load_model(args.model)

    # Preprocess image
    print(f"[*] Preprocessing: {args.image}")
    t0 = time.time()
    pixel_values = preprocess_image(args.image)
    t1 = time.time()
    print(f"    Preprocessing:  {(t1 - t0) * 1000:.0f} ms")

    # Run inference
    print(f"[*] Running inference ...")
    t0 = time.time()
    embedding = run_inference(session, pixel_values)
    t1 = time.time()
    print(f"    Inference:     {(t1 - t0) * 1000:.0f} ms")

    # Print result
    print_embedding_info(embedding, f"({Path(args.model).name})")

    # Optional quality comparison
    if args.compare:
        from PIL import Image  # noqa: F811 — needed for compare function
        compare_with_pytorch(embedding, args.image)


if __name__ == "__main__":
    main()