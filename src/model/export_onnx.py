"""
export_onnx.py
────────────────────────────────────────────
  Export the CLIP vision encoder from PyTorch → ONNX (fp32).
  The projection + L2 normalization happen in Python post-processing
  to avoid ONNX shape-inference bugs.

  Usage:
      python src/model/export_onnx.py

  Output:
      models/clip_vision_fp32.onnx      (vision encoder, 768-d pooler output)
      models/visual_projection.npy       (projection weights, 512×768)
──────────────────────────────────────────────────────────────────
"""

from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from transformers import CLIPModel, CLIPProcessor

_MODEL_NAME = "openai/clip-vit-base-patch32"
_OUT_DIR = Path("models")


class CLIPVisionEncoderRaw(nn.Module):
    """
    Vision encoder only — no projection, no L2 norm.
    Input:  pixel_values  (1, 3, 224, 224)  float32
    Output: pooler_output (1, 768)           float32
    """

    def __init__(self, model: CLIPModel):
        super().__init__()
        self.vision_model = model.vision_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixel_values).pooler_output


def export_vision(model: CLIPModel, device: str) -> tuple[Path, Path]:
    """
    Export the vision encoder to ONNX + projection weights as .npy.
    """
    wrapper = CLIPVisionEncoderRaw(model).to(device)
    wrapper.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device=device)
    onnx_path = _OUT_DIR / "clip_vision_fp32.onnx"

    # Export to temp, then re-save with weights embedded
    tmp_path = onnx_path.with_suffix(".tmp.onnx")
    torch.onnx.export(
        wrapper,
        dummy_input,
        tmp_path,
        input_names=["pixel_values"],
        output_names=["pooler_output"],
        opset_version=17,
        do_constant_folding=True,
    )

    model_onnx = onnx.load(str(tmp_path))
    onnx.save(model_onnx, str(onnx_path))
    tmp_path.unlink(missing_ok=True)
    (tmp_path.with_suffix(".onnx.data")).unlink(missing_ok=True)

    size_mb = onnx_path.stat().st_size / 1_000_000
    print(f"[OK] Vision encoder -> {onnx_path}  ({size_mb:.0f} MB)")

    # Save projection weights: this is the visual_projection layer
    # that projects 768-d pooler_output → 512-d shared embedding space.
    proj_weights = model.visual_projection.weight.detach().cpu().numpy()
    # shape: (512, 768) — this is the weight matrix without bias
    weights_path = _OUT_DIR / "visual_projection.npy"
    np.save(str(weights_path), proj_weights)
    print(
        f"[OK] Projection weights -> {weights_path}  "
        f"({list(proj_weights.shape)}, {proj_weights.nbytes / 1_000_000:.0f} MB)"
    )

    return onnx_path, weights_path


def main() -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading CLIP model: {_MODEL_NAME}")
    model = CLIPModel.from_pretrained(_MODEL_NAME)
    _ = CLIPProcessor.from_pretrained(_MODEL_NAME)
    model.eval()

    export_vision(model, "cpu")

    print("[*] Done.")
    print("    Next: python src/model/quantize.py")


if __name__ == "__main__":
    main()
