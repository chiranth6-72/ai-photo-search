---
type: task
status: closed
labels: wayfinder:task
resolved: 2025-03-26
---

## Resolution

CLIP ViT-B/32 loaded via HuggingFace `transformers`. Script produces 768-d embeddings with L2 norm = 1.0. Model caching works (first download ~340MB). Key learning: vision encoder output is 768-d (not 512-d). Unicode box-drawing chars don't print on Windows CP-1252 terminals.

## Question

Write the first piece of working code: take a photo, run it through a CLIP model (from HuggingFace / ONNX), and print its embedding vector to the console.

### Why this ticket exists

- Establishes the ML toolchain (Python environment, model loading, inference, transforms)
- Produces a real embedding we can inspect, store, and later search against
- Unblocks every subsequent ticket (model selection, vector store, search)

### What success looks like

A single script (`python hello_embedding.py --image photo.jpg`) that:
1. Loads a pre-trained CLIP model (any variant — we can refine later)
2. Loads and preprocesses the image
3. Runs inference
4. Prints the embedding vector (first 10 dims + shape)

### Constraints

- Prefer the **lightest** path that works (HuggingFace `transformers` or `onnx` — whichever is fewer lines)
- This is a learning ticket: we'll read docs, fix errors, talk through what we're doing
- No vector DB yet — just print to console

### Resources

- [CLIP HuggingFace docs](https://huggingface.co/docs/transformers/model_doc/clip)
- [MobileCLIP paper](https://arxiv.org/abs/2311.17049)
- [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/)

### Blocked by

*(none — this is the first ticket)*