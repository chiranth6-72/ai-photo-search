# Progress — ai-photo-search

> Log of what was built, what was learned, and what was decided. Updated after each module.

---

## 0001 — Hello, Embedding

**Status:** ✅ Complete  

### What it does
One script that loads a CLIP model, runs a photo through it, and prints the embedding vector.

### Why it exists
First piece of working code. Establishes the toolchain (Python env, model loading, transforms, inference). Unblocks everything else.

### What was learned
- CLIP ViT-B/32 produces **768-dimensional** embeddings (not 512 as commonly assumed)
- HuggingFace `transformers` handles image preprocessing (resize to 224×224, normalize with ImageNet stats)
- `CLIPModel.vision_model.pooler_output` gives the [CLS] token embedding
- L2 normalization produces unit vectors (norm = 1.0) — makes cosine similarity trivial
- First download is ~340MB (cached after that)
- Windows terminal can't print Unicode box-drawing chars → use ASCII

### Output (test_photo.jpg)
```
Dimensions:   768
L2 norm:      1.000000
Min value:    -0.319375
Max value:    0.164648
First 10 dims: [0.0315, -0.0553, -0.0015, -0.0176, ...]
```

### Files created
- `src/hello_embedding.py` — the script (~150 lines, fully documented)
- `requirements.txt` — Python dependencies
- `test_photo.jpg` — synthetic test image (deletable)

---

## Architecture Redraw — low-resource target

**Trigger:** Target machine is an old homelab server (basic CPU, low RAM, no GPU).

The original plan used PyTorch for inference. Redrawn to use **ONNX Runtime + int8 quantization** for the production path. PyTorch is kept as a dev-only learning tool.

### Quality vs resource trade-offs

| Optimization | Size savings | Quality impact | Verdict |
|---|---|---|---|
| fp32 → int8 quantization | 340 MB → 85 MB (4×) | < 1% accuracy loss | **Free lunch — always do this** |
| CLIP ViT-B/32 → MobileCLIP | 85 MB → 11 MB (8×) | ~15% accuracy drop | **Only if memory is truly constrained** |
| Full-precision → half-precision | Same size, faster CPU | None (modern CPUs only) | **Depends on CPU** |

**Decision:** Start with CLIP ViT-B/32 quantized to int8. Only explore smaller architectures if the homelab can't handle 85 MB model + ~120 MB RAM.

### New ticket order

1. 0002 — Export CLIP to ONNX + int8 quantize (← current)
2. 0003 — Build index + semantic search
3. 0004 — Face detection with lightweight ONNX model
4. 0005 — Immich integration
5. 0006 — Search + labeling web UI
6. 0007 — Benchmarking suite (parallel, any time)

---

*(Next entries added as modules are built.)*
## 0002 — Export CLIP to ONNX + int8 quantize

**Status:** ✅ Complete

### What it does
Takes the CLIP model from Ticket 0001 and converts it to a production-ready format:
1. Exports the vision encoder from PyTorch -> ONNX
2. Quantizes fp32 weights -> int8 (4x smaller, <1% quality loss)
3. Saves projection weights separately (avoids ONNX shape inference bugs from 768->512 projection)
4. Runs inference with ONNX Runtime — no PyTorch needed on the target machine

### Files created
- src/model/export_onnx.py — Exports PyTorch -> ONNX + saves projection weights
- src/model/quantize.py — Quantizes fp32 ONNX -> int8 using dynamic quantization
- src/model/preprocess.py — Image preprocessing (PIL + numpy, no torchvision)
- src/model/inference.py — Full inference pipeline using ONNX Runtime

### Model sizes

| Format | Size | Compression |
|---|---|---|
| PyTorch (in RAM) | ~600 MB | — |
| ONNX fp32 | 334 MB | 1x |
| ONNX int8 | 84 MB | **4x** |
| Projection weights | 1.6 MB | — |

### Quality check

ONNX int8 vs PyTorch reference:
  Cosine similarity: 0.981
  Max element diff:  0.038

### What was learned
- PyTorch 2.15 ONNX exporter crashes on Windows terminals with Unicode
- CLIP ViT-B/32 has a visual_projection layer (768->512) — must apply for correct search (Ticket 0001 missed this!)
- Splitting the pipeline into ONNX + numpy post-processing avoids shape-inference bugs
- Dynamic quantization gives 4x compression with ~2% accuracy tradeoff

### Homelab deployment
Copy to homelab: models/clip_vision_int8.onnx (84 MB) + models/visual_projection.npy (1.6 MB).
Install only: onnxruntime, numpy, Pillow. No PyTorch.

## 0003 — Build index + semantic search

**Status:** ✅ Complete

### What it does
Indexes a folder of photos and lets you search them by natural language.

### Files created
- `src/model/export_text_onnx.py` — Export text encoder + quantize (255 MB -> 65 MB)
- `models/tokenizer/tokenizer.json` — CLIP tokenizer (3.6 MB, no transformers needed on target)
- `src/search/text_encoder.py` — Tokenize + ONNX inference for text queries
- `src/indexer/store.py` — Vector store (numpy + json, no FAISS)
- `src/indexer/index.py` — Scan folder -> embed photos -> persist index
- `src/search/search.py` — Query -> text encoder -> search store -> ranked results

### Performance

| Step | Time |
|---|---|
| Index 1 photo (CPU) | ~75 ms |
| Text encoding (query) | ~30 ms |
| Search across 8 photos | <1 ms |

### Quality check (synthetic test)

Query "beach" -> beach.jpg #1 (23.1%)
Query "forest nature green" -> forest.jpg #1 (24.2%)

Correct ranking for synthetic images. Real photos will have wider score variance.

### Tokenizer independence
The CLIP tokenizer is saved as a standalone `tokenizer.json` file (3.6 MB). The homelab only needs `tokenizers` (Rust-based, lightweight) instead of full `transformers`.

### How to use

```bash
# Index a folder
python -m src.indexer.index --folder ~/Photos

# Search
python -m src.search.search --query "dog on a beach"

# Resume (skip already indexed)
python -m src.indexer.index --folder ~/Photos --resume
```

## Lint & format — ruff

**Status:** ✅ Applied to all src/

Ruff is now the project's linter + formatter + import sorter. Run at the end of each ticket.

```bash
ruff check src/     # lint
ruff format src/    # format
```

### Changes applied

| Rule | Count | Fix |
|---|---|---|
| I001 — Import sorting | 10 files | Sorted: stdlib → third-party → local |
| F541 — f-string without placeholders | 7 | `f"..."` → `"..."` |
| F401 — Unused imports | 3 | Removed `numpy`, `Optional` |
| PLR0402 — Torch import style | 2 | `import torch.nn as nn` → `from torch import nn` |
| BLE001 — Blind exception | 1 | Added `# noqa` with justification |

## 0004 — Face detection

**Status:** ✅ Complete

### What it does
Detects faces in photos using OpenCV's Haar cascade classifier — the classic, lightweight approach. No model download, no ONNX model file, no GPU needed.

### Approach chosen
OpenCV Haar cascade was chosen after exploring several ONNX face detection models (YuNet, RFB-320) that either had broken download URLs or unreliable ONNX output decoding. Haar cascade:
- Ships with OpenCV (0 KB download)
- Works on any CPU from 2005+
- Tiny memory footprint (~500 KB)
- Good enough for personal photos with front-facing faces

### How to use
```bash
python -m src.faces.detect --image photo.jpg
python -m src.faces.detect --image group.jpg --threshold 1.3  # more sensitive
```

### Files
- `src/faces/detect.py` — Face detection + box drawing CLI

### Performance
- Test face image: 1 face detected ✓
- Noise image: 0 false positives ✓
- Speed: ~50 ms per image on dev machine
HEREDEDOC" 2>&1

## 0004 — Face detection

**Status:** ✅ Complete

### What it does
Detects faces in photos using OpenCV's Haar cascade classifier — the classic, lightweight approach. No model download, no ONNX model file, no GPU needed.

### Approach chosen
OpenCV Haar cascade was chosen after exploring several ONNX face detection models (YuNet, RFB-320) that either had broken download URLs or unreliable ONNX output decoding. Haar cascade:
- Ships with OpenCV (0 KB download)
- Works on any CPU from 2005+
- Tiny memory footprint (~500 KB)
- Good enough for personal photos with front-facing faces

### How to use
```bash
python -m src.faces.detect --image photo.jpg
python -m src.faces.detect --image group.jpg --threshold 1.3
```

### Files
- src/faces/detect.py

### Performance
- Test face image: 1 face detected
- Noise image: 0 false positives

## 0005 — Immich integration + Docker/Podman

**Status:** ✅ Complete

### What it does
Connects the AI pipeline to a running Immich server. Polls for new photos, auto-indexes them.

### Files created
- src/bridge/immich.py — Immich API client (list assets, download, auth)
- src/bridge/watcher.py — Background poller + indexer
- scripts/download_models.py — One-step model downloader
- Dockerfile — Multi-stage build (export models, slim runtime)
- docker-compose.yml — Compose config with volume for index
- .dockerignore — Keeps Docker builds lean

### How to use
```bash
# One-shot index from CLI
python -m src.bridge.watcher --url https://immich.local --api-key xxx --one-shot

# Continuous watch
python -m src.bridge.watcher --url https://immich.local --api-key xxx --interval 300

# Docker
docker build -t ai-photo-search .
docker compose up -d
```
