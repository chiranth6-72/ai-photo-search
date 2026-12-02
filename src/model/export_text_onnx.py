"""
export_text_onnx.py
────────────────────────────────────────────
  Export the CLIP text encoder from PyTorch → ONNX (fp32).
  Then quantize to int8.

  The text encoder turns a search query like "dog on a beach"
  into a 512-d embedding in the same space as image embeddings.

  Usage:
      PYTHONIOENCODING=utf-8 python src/model/export_text_onnx.py

  Output:
      models/clip_text_fp32.onnx     (text encoder, ~240 MB)
      models/clip_text_int8.onnx     (quantized, ~60 MB)
──────────────────────────────────────────────────────────────────
"""

from pathlib import Path

import onnx
import torch
from torch import nn
from transformers import CLIPModel, CLIPProcessor

_MODEL_NAME = "openai/clip-vit-base-patch32"
_OUT_DIR = Path("models")


class CLIPTEXTEncoderWrapper(nn.Module):
    """
    Text encoder + projection + L2 norm.

    Input:  input_ids      (1, 77)   int32
            attention_mask (1, 77)   int32
    Output: embedding      (1, 512)  float32  (L2-normalized)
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


def export_text(model: CLIPModel) -> Path:
    """Export text encoder + projection to ONNX (fp32)."""
    wrapper = CLIPTEXTEncoderWrapper(model).to("cpu")
    wrapper.eval()

    dummy_ids = torch.ones(1, 77, dtype=torch.int32)
    dummy_mask = torch.ones(1, 77, dtype=torch.int32)

    fp32_path = _OUT_DIR / "clip_text_fp32.onnx"

    # Export to temp, then re-save with weights embedded
    tmp_path = fp32_path.with_suffix(".tmp.onnx")
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        tmp_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["text_embedding"],
        opset_version=17,
        do_constant_folding=True,
    )

    model_onnx = onnx.load(str(tmp_path))
    onnx.save(model_onnx, str(fp32_path))
    tmp_path.unlink(missing_ok=True)
    (tmp_path.with_suffix(".onnx.data")).unlink(missing_ok=True)

    size_mb = fp32_path.stat().st_size / 1_000_000
    print(f"[OK] Text encoder -> {fp32_path}  ({size_mb:.0f} MB)")
    return fp32_path


def quantize(fp32_path: Path) -> Path:
    """Quantize fp32 → int8."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path = fp32_path.with_name("clip_text_int8.onnx")
    print("[*] Quantizing ...")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    size_mb = int8_path.stat().st_size / 1_000_000
    in_size = fp32_path.stat().st_size / 1_000_000
    print(
        f"[OK] Quantized -> {int8_path}  ({size_mb:.0f} MB, "
        f"{in_size / size_mb:.1f}x compression)"
    )
    return int8_path


def main() -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[*] Loading CLIP model: {_MODEL_NAME}")
    model = CLIPModel.from_pretrained(_MODEL_NAME)
    _ = CLIPProcessor.from_pretrained(_MODEL_NAME)
    model.eval()

    fp32_path = export_text(model)
    int8_path = quantize(fp32_path)

    print("[*] Done. Text encoder ready for search.")
    print(
        f"    Use: models/clip_text_int8.onnx ({int8_path.stat().st_size / 1_000_000:.0f} MB)"
    )


if __name__ == "__main__":
    main()
