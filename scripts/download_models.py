"""
download_models.py
────────────────────────────────────────────
  Download pre-trained models for ai-photo-search.
  Run this once before using the tool, or the first
  time you run it.

  Usage:
      python scripts/download_models.py
      python scripts/download_models.py --models-dir /app/models
──────────────────────────────────────────────────────────────────
"""

import argparse
from pathlib import Path

import onnxruntime as ort

# ── Models to download ──────────────────────────────────────────
# Each entry: (local_path, source_description, download_func)

MODELS = []


def _download_vision() -> None:
    """Export then quantize the vision encoder."""
    from src.model.export_onnx import main as export_vision

    print("[*] Exporting vision encoder (PyTorch -> ONNX) ...")
    export_vision()


def _download_text() -> None:
    """Export then quantize the text encoder."""
    from src.model.export_text_onnx import main as export_text

    print("[*] Exporting text encoder (PyTorch -> ONNX) ...")
    export_text()


def _download_tokenizer() -> None:
    """Save the CLIP tokenizer as standalone JSON."""
    from transformers import CLIPTokenizer

    tok_dir = Path("models/tokenizer")
    tok_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    tokenizer.save_pretrained(str(tok_dir))
    print(f"[OK] Tokenizer saved to {tok_dir}")


def download_all(models_dir: str) -> None:
    """Download all required models."""
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ai-photo-search — model download")
    print("=" * 60)
    print(f"  Models directory: {models_path.absolute()}")
    print(f"  ONNX Runtime version: {ort.__version__}")
    print()

    # Check if already downloaded
    vision_int8 = models_path / "clip_vision_int8.onnx"
    projection = models_path / "visual_projection.npy"

    if vision_int8.is_file() and projection.is_file():
        vision_mb = vision_int8.stat().st_size / 1_000_000
        proj_kb = projection.stat().st_size / 1_000
        print("[OK] Vision model already downloaded:")
        print(f"      {vision_int8.name} ({vision_mb:.0f} MB)")
        print(f"      {projection.name} ({proj_kb:.0f} KB)")
    else:
        _download_vision()

    text_int8 = models_path / "clip_text_int8.onnx"
    if text_int8.is_file():
        text_mb = text_int8.stat().st_size / 1_000_000
        print(f"[OK] Text model already downloaded: ({text_mb:.0f} MB)")
    else:
        _download_text()

    tok_file = models_path / "tokenizer" / "tokenizer.json"
    if tok_file.is_file():
        print("[OK] Tokenizer already downloaded")
    else:
        _download_tokenizer()

    print()
    print("[OK] All models ready.")
    print(
        f"     Vision: {vision_int8} ({vision_int8.stat().st_size / 1_000_000:.0f} MB)"
    )
    print(f"     Text:   {text_int8} ({text_int8.stat().st_size / 1_000_000:.0f} MB)")
    print(f"     Proj:   {projection} ({projection.stat().st_size / 1_000:.0f} KB)")
    print(f"     Tok:    {tok_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AI models")
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory to store models",
    )
    args = parser.parse_args()
    download_all(args.models_dir)


if __name__ == "__main__":
    main()
