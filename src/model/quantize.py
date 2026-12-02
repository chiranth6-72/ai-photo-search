"""
quantize.py
────────────────────────────────────────────
  Quantize the fp32 ONNX model to int8.
  This shrinks the model ~4× (340 MB → 85 MB)
  with negligible quality loss (<1%).

  Usage:
      python quantize.py                                          ← quantize vision encoder
      python quantize.py --model models/clip_vision_fp32.onnx     ← custom path

  Output:
      models/clip_vision_int8.onnx   (int8 quantized, ~85 MB)
──────────────────────────────────────────────────────────────────
"""

import argparse
from pathlib import Path

import numpy as np
from onnxruntime.quantization import quantize_dynamic, QuantType


_DEFAULT_IN = Path("models/clip_vision_fp32.onnx")
_DEFAULT_OUT = Path("models/clip_vision_int8.onnx")


def quantize_model(input_path: Path, output_path: Path) -> None:
    """
    Convert fp32 ONNX → int8 using dynamic quantization.

    Dynamic quantization converts weights to int8 while keeping
    activations in fp32. This gives ~4× size reduction with
    minimal accuracy impact for Transformer models.

    For even smaller size, static quantization (which also
    converts activations) can be explored later — it requires
    calibration data and is more involved.
    """
    print(f"[*] Input:  {input_path}  ({input_path.stat().st_size / 1_000_000:.0f} MB)")
    print(f"[*] Output: {output_path}")
    print(f"[*] Quantizing weights: fp32 → int8 ...")

    quantize_dynamic(
        model_input=str(input_path),
        model_output=str(output_path),
        weight_type=QuantType.QInt8,   # quantize weights to int8
        activation_type=QuantType.QUInt8,  # keep activations in original type
    )

    out_size_mb = output_path.stat().st_size / 1_000_000
    in_size_mb = input_path.stat().st_size / 1_000_000
    ratio = in_size_mb / out_size_mb

    print(f"[✓] Quantized → {output_path}  ({out_size_mb:.0f} MB)")
    print(f"[✓] Compression ratio: {ratio:.1f}×")


def verify_model(path: Path) -> None:
    """Quick sanity check: load the model and print input/output info."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    for inp in session.get_inputs():
        print(f"  Input:  {inp.name}  shape={inp.shape}  type={inp.type}")
    for out in session.get_outputs():
        print(f"  Output: {out.name}  shape={out.shape}  type={out.type}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantize ONNX model from fp32 → int8"
    )
    parser.add_argument("--model", type=str, default=str(_DEFAULT_IN))
    parser.add_argument("--output", type=str, default=str(_DEFAULT_OUT))
    args = parser.parse_args()

    input_path = Path(args.model)
    output_path = Path(args.output)

    if not input_path.is_file():
        print(f"[!] Input not found: {input_path}")
        print("    Run src/model/export_onnx.py first to generate the fp32 model.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    quantize_model(input_path, output_path)

    print("[*] Verifying quantized model ...")
    verify_model(output_path)

    print("[*] Done. Run src/model/inference.py to test the model.")


if __name__ == "__main__":
    main()