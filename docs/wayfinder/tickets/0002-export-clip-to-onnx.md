---
type: task
status: closed
labels: wayfinder:task
resolved: 2025-12-02
---

## Question

Export the CLIP vision encoder (from Ticket 0001) to ONNX format, quantize it to int8, and run inference using ONNX Runtime instead of PyTorch.

### Why this ticket exists

- PyTorch is too heavy for the homelab target (~400 MB install, loads CUDA libs even on CPU)
- ONNX Runtime is ~20 MB and runs on any CPU with SSE2 (circa 1999+)
- int8 quantization shrinks the model from 340 MB → ~85 MB with negligible quality loss
- This is the production inference path; everything after this depends on it

### Deliverables

1. `src/model/export_onnx.py` — Exports CLIP vision encoder from PyTorch → ONNX (fp32)
2. `src/model/quantize.py` — Quantizes the ONNX model to int8
3. `src/model/inference.py` — Loads the quantized ONNX model and runs inference on an image
4. A runnable demo: `python inference.py --image photo.jpg` that prints the embedding using ONNX Runtime

### What we'll learn

- The ONNX format (computation graph, not framework-specific)
- How to export from PyTorch to ONNX (tracing vs scripting)
- What int8 quantization does to weights and activations
- How ONNX Runtime compares to PyTorch (speed, memory, startup time)

### Resources

- [PyTorch ONNX export docs](https://pytorch.org/docs/stable/onnx.html)
- [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/)
- [ONNX quantization (ORT) docs](https://onnxruntime.ai/docs/performance/quantization.html)

### Blocked by

None — Ticket 0001 confirmed the model works.