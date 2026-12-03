# ai-photo-search

> **Self-hosted, AI-powered semantic search for your private photo library.**  
> Like Google Photos — but all local, no cloud, no telemetry.

---

## What it does

Type a description like `"dog on a beach"` or `"birthday cake with candles"` and find matching photos — even if the files have no tags, no captions, and no metadata. All inference runs **on your own machine**, never hitting an external API.

| Feature | What it uses | How |
|---|---|---|
| **Semantic search** | CLIP ViT-B/32 via ONNX Runtime | Image + text → shared 512‑d embedding space → cosine similarity |
| **Face detection** | OpenCV Haar cascade | Built into OpenCV, zero download, works on any CPU |
| **Immich integration** | Immich REST API + polling watcher | Auto‑indexes new uploads, continuous sync |

### Built for low-resource hardware

The model is quantized to **int8** (84 MB instead of 340 MB) and inference uses **ONNX Runtime** instead of PyTorch — no CUDA, no AVX requirement, no heavy framework on the target machine. Runs comfortably on a **2012 Pentium with 4 GB DDR3**.

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download/export models (needs PyTorch once)
python scripts/download_models.py

# 3. Index a folder of photos
python -m src.indexer.index --folder ~/Photos

# 4. Search by description
python -m src.search.search --query "dog on a beach"

# 5. Start the web UI
python -m src.server.app
# → Open http://localhost:8000
```

---

## Usage

### Index a folder

```bash
python -m src.indexer.index --folder ~/Photos --output models/my_index
# Resume (skip already indexed)
python -m src.indexer.index --folder ~/Photos --output models/my_index --resume
```

### Search from the CLI

```bash
python -m src.search.search --query "sunset over mountains"
python -m src.search.search --query "birthday cake" --k 20
```

### Detect faces

```bash
python -m src.faces.detect --image group_photo.jpg
```

### Immich integration

```bash
# One-shot index
python -m src.bridge.watcher \
  --url https://immich.your-server.com \
  --api-key your-key \
  --one-shot

# Continuous polling (every 5 min)
python -m src.bridge.watcher \
  --url https://immich.your-server.com \
  --api-key your-key \
  --interval 300
```

### Web UI

```bash
python -m src.server.app --port 8000
```

Open http://localhost:8000, type a query, see ranked photo results.

---

## Docker / Podman

```bash
docker build -t ai-photo-search .
docker compose up -d
```

For full instructions see the [Docker deployment section](#docker-podman-deployment) below.

---

## Project structure

```
src/
├── hello_embedding.py    # PyTorch CLIP — dev learning path
├── model/
│   ├── export_onnx.py    # PyTorch → ONNX export
│   ├── export_text_onnx.py
│   ├── quantize.py        # fp32 → int8 quantization
│   ├── preprocess.py      # PIL+numpy image preprocessing
│   └── inference.py       # ONNX Runtime inference pipeline
├── indexer/
│   ├── store.py           # Vector store (numpy+json, no FAISS)
│   └── index.py           # Folder scanner + indexer
├── search/
│   ├── text_encoder.py    # Tokenizer + text ONNX inference
│   └── search.py          # Query → search → results CLI
├── faces/
│   └── detect.py          # Face detection (Haar cascade)
├── bridge/
│   ├── immich.py          # Immich REST API client
│   └── watcher.py         # Poll Immich + auto-index
└── server/
    └── app.py             # FastAPI web UI

bench/                     # Benchmarking suite
├── benchmark.py           # Speed, memory, quality measurement
├── compare.py             # Side-by-side before/after comparison

models/                    # (tracked: tokenizer.json, visual_projection.npy)
                           # (ignored: *.onnx, index.*)

docs/wayfinder/            # Project map & decision tickets

scripts/download_models.py # One-step model downloader
```

---

## Why all local?

| Cloud service | What it offers | What you give up |
|---|---|---|
| Google Photos | Semantic search, face grouping | Your photos train their models |
| Apple Photos | On-device AI | Apple ecosystem lock-in |
| **ai-photo-search** | Semantic search + face detection | Nothing — it's on your server |

Your photos never leave your machine. The model runs on your CPU, your embeddings stay on your disk, your search queries are processed locally.

---

## Benchmark (dev machine)

| Metric | Value |
|---|---|
| Inference speed | 63.7 ms per image (mean, 5 runs) |
| Memory overhead | 109 MB peak over baseline |
| Model size | 84 MB (int8 quantized CLIP) |
| Search (10K photos) | <5 ms (flat dot product) |

Estimated on a 2012 Pentium + 4 GB DDR3: ~300 ms per image, ~6 minutes per 1K photos.

---

## Docker / Podman Deployment

### Build the image

```bash
docker build -t ai-photo-search .
```

The build is **multi-stage**: a builder stage installs PyTorch temporarily to export CLIP → ONNX models, then a slim runtime stage copies only the ONNX files + lightweight deps. The final image has no PyTorch, no CUDA.

### Run with Docker Compose

```bash
cp docker-compose.yml docker-compose.override.yml
# Edit docker-compose.override.yml with your Immich URL + API key
docker compose up -d
```

### Run with Podman directly

```bash
podman run -d \
  --name ai-photo-search \
  --restart unless-stopped \
  -v ai_photo_index:/app/models \
  -e IMMICH_SERVER_URL=https://immich.your-server.com \
  -e IMMICH_API_KEY=your-key \
  ai-photo-search \
  --url https://immich.your-server.com \
  --api-key your-key \
  --output models/immich_index \
  --interval 300
```

### Environment variables

| Variable | Description |
|---|---|
| `IMMICH_SERVER_URL` | Immich server URL |
| `IMMICH_API_KEY` | Immich API key (recommended) |
| `IMMICH_EMAIL` | Immich login email (fallback) |
| `IMMICH_PASSWORD` | Immich password (fallback) |

---

## Papers implemented

- **CLIP** — *Learning Transferable Visual Models From Natural Language Supervision* (Radford et al., 2021)
- **ONNX** — Open Neural Network Exchange format (model portability)
- **Dynamic quantization** — int8 weight quantization for 4× compression

---

## Related

- [Immich](https://github.com/immich-app/immich) — Self-hosted photo management
- [ONNX Runtime](https://onnxruntime.ai/) — Cross-platform inference engine
- [OpenCV](https://opencv.org/) — Computer vision library (face detection)