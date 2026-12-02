"""
export_onnx.py
────────────────────────────────────────────
  Export the CLIP vision encoder from PyTorch → ONNX (fp32).
  Also optionally export the text encoder.

  This script needs PyTorch + transformers. It runs on your
  dev machine, not the homelab. The resulting .onnx file is
  copied to the target machine.

  Usage:
      python export_onnx.py                           ← vision encoder only
      python export_onnx.py --include-text            ← also exports text encoder

  Output:
      models/clip_vision_fp32.onnx     (vision encoder, ~340 MB)
      models/clip_text_fp32.onnx       (text encoder, ~240 MB, optional)
──────────────────────────────────────────────────────────────────
"""

import argparse
from pathlib import Path

import onnx
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor


_MODEL_NAME = "openai/clip-vit-base-patch32"
_OUT_DIR = Path("models")


# ── Wrapper module for ONNX export ──────────────────────────────
# ONNX exports a single torch.nn.Module. We wrap CLIP's vision
# encoder + projection layer into one module so the ONNX graph
# contains everything from pixel input → final embedding.

class CLIPVisionEncoderWrapper(nn.Module):
    """
    Wraps CLIP's vision encoder + projection into one module.

    Input:  pixel_values  (1, 3, 224, 224)  float32
    Output: embedding     (1, 768)           float32  (L2-normalized)
    """
    def __init__(self, model: CLIPModel):
        super().__init__()
        self.vision_model = model.vision_model
        self.visual_projection = model.visual_projection

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        vision_out = self.vision_model(pixel_values)
        pooled = vision_out.pooler_output               # (1, 768)
        projected = self.visual_projection(pooled)       # (1, 768)
        return projected / projected.norm(dim=-1, keepdim=True)


class CLIPTEXTEncoderWrapper(nn.Module):
    """
    Wraps CLIP's text encoder + projection.

    Input:  input_ids      (1, 77)   int32
            attention_mask (1, 77)   int32
    Output: embedding      (1, 768)  float32  (L2-normalized)
    """
    def __init__(self, model: CLIPModel):
        super().__init__()
        self.text_model = model.text_model
        self.text_projection = model.text_projection

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        text_out = self.text_model(input_ids, attention_mask)
        pooled = text_out.pooler_output
        projected = self.text_projection(pooled)
        return projected / projected.norm(dim=-1, keepdim=True)


# ── Export function ─────────────────────────────────────────────

def export_and_embed_weights(
    wrapper: nn.Module,
    dummy_input,
    out_path: Path,
    input_names: list[str],
    output_names: list[str],
) -> Path:
    """
    Export to ONNX, then embed external weight data into the .onnx file.

    PyTorch 2.15+ exports weights as a separate .onnx.data file by default.
    ONNX Runtime (especially older versions) handles this fine, but
    quantization tools sometimes struggle with it. We embed the weights
    for maximum compatibility.
    """
    # Step 1: Export with external data
    tmp_path = out_path.with_suffix(".tmp.onnx")
    torch.onnx.export(
        wrapper,
        dummy_input,
        tmp_path,
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
    )

    # Step 2: Load the ONNX model and save with embedded weights
    model = onnx.load(str(tmp_path))
    onnx.save(model, str(out_path))

    # Cleanup temp files
    tmp_path.unlink(missing_ok=True)
    data_path = tmp_path.with_suffix(".onnx.data")
    data_path.unlink(missing_ok=True)

    size_mb = out_path.stat().st_size / 1_000_000
    print(f"[✓] Exported → {out_path}  ({size_mb:.0f} MB)")
    return out_path


def export_vision(model: CLIPModel, device: str) -> Path:
    """Export vision encoder to ONNX."""
    wrapper = CLIPVisionEncoderWrapper(model).to(device)
    wrapper.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device=device)

    return export_and_embed_weights(
        wrapper=wrapper,
        dummy_input=dummy_input,
        out_path=_OUT_DIR / "clip_vision_fp32.onnx",
        input_names=["pixel_values"],
        output_names=["image_embedding"],
    )


def export_text(model: CLIPModel, device: str) -> Path:
    """Export text encoder to ONNX."""
    wrapper = CLIPTEXTEncoderWrapper(model).to(device)
    wrapper.eval()

    dummy_ids = torch.ones(1, 77, dtype=torch.int32, device=device)
    dummy_mask = torch.ones(1, 77, dtype=torch.int32, device=device)

    return export_and_embed_weights(
        wrapper=wrapper,
        dummy_input=(dummy_ids, dummy_mask),
        out_path=_OUT_DIR / "clip_text_fp32.onnx",
        input_names=["input_ids", "attention_mask"],
        output_names=["text_embedding"],
    )


# ── Entry point ─────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export CLIP encoders from PyTorch → ONNX"
    )
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="Also export the text encoder (needed for search queries)",
    )
    args = parser.parse_args()

    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading CLIP model: {_MODEL_NAME}")
    model = CLIPModel.from_pretrained(_MODEL_NAME)
    _ = CLIPProcessor.from_pretrained(_MODEL_NAME)  # cache
    model.eval()

    export_vision(model, "cpu")

    if args.include_text:
        export_text(model, "cpu")

    print("[*] Done. Run src/model/quantize.py next to shrink the model.")


if __name__ == "__main__":
    main()