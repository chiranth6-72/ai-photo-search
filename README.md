# ai-photo-search

> **Self-hosted, AI-powered semantic search and face labeling for your private photo library.** Like Google Photos — but all local, no cloud, no telemetry.

---

## What this is

A lightweight AI plugin that adds **semantic search** ("dog on a beach", "birthday cake with candles") and **face labeling** (detect persons → user names them → auto-tag future photos) on top of any self-hosted photo server.

| Feature | What it does | Paper inspiration |
|---|---|---|
| **Semantic search** | Type "sunset over mountains" → find matching photos | CLIP (Radford 2021), MobileCLIP (Vasu 2023) |
| **Face recognition** | Detect faces, let you name them, auto-tag on future uploads | ArcFace (Deng 2019), MTCNN (Zhang 2016) |
| **Privacy-first** | Embeddings and labels stay on your server. No data ever leaves. | — |

Primarily targets **[Immich](https://github.com/immich-app/immich)** but architected to be server-agnostic.

---

## Status

🚧 **Early exploration.** This is a side project and a learning journey. The map is being charted in [`docs/wayfinder/`](docs/wayfinder/README.md).

- [x] Project scoped, destination named
- [ ] First ticket claimed
- [ ] MVP: can search a folder of photos by natural language
- [ ] MVP: can detect and label faces
- [ ] Immich integration
- [ ] Docker deployment

---

## Why build this?

| Cloud service | What they offer | What you give up |
|---|---|---|
| Google Photos | Semantic search, face grouping | Your photos train their models |
| Apple Photos | On-device AI | Apple ecosystem lock-in |
| Immich / PhotoPrism | Self-hosted, no AI search | No semantic search, no face recognition |

**This project fills the gap:** you keep your server, your photos, your privacy — and get the AI features that make Google Photos convenient.

---

## Quick start (once there's something to run)

```bash
# Clone
git clone https://github.com/<you>/ai-photo-search
cd ai-photo-search

# Install
pip install -r requirements.txt

# Index a folder of photos
python ai_photo_search/index.py --path ~/Photos

# Search
python ai_photo_search/search.py --query "dog on a beach"
```

*(This doesn't work yet. First ticket is being worked.)*

---

## Project structure (planned)

```
ai-photo-search/
├── ai_photo_search/         # Python package
│   ├── search/              # Semantic search (CLIP-based)
│   │   ├── encoder.py
│   │   ├── index.py
│   │   └── query.py
│   ├── faces/               # Face detection & recognition
│   │   ├── detect.py        # MTCNN
│   │   ├── embed.py         # ArcFace
│   │   └── label.py         # Label management
│   ├── bridge/              # Integration layer
│   │   ├── immich.py        # Immich API adapter
│   │   └── filesystem.py    # Generic folder watcher
│   └── server/              # Optional web UI
├── models/                  # Downloaded model weights
├── docs/
│   └── wayfinder/           # Project map & decision tickets
├── tests/
└── README.md
```

---

## Docker / Podman Deployment

### Build the image

```bash
docker build -t ai-photo-search .
```

This uses a **multi-stage build**:
1. A builder stage installs PyTorch and exports CLIP → ONNX models
2. A runtime stage copies only the ONNX files (~150 MB) + lightweight deps

The final image contains only ONNX Runtime, numpy, Pillow, and OpenCV — no PyTorch, no CUDA.

### Run with Docker Compose

```bash
# 1. Copy and edit the compose file
cp docker-compose.yml docker-compose.override.yml
# Edit docker-compose.override.yml with your Immich server URL and API key

# 2. Build and start
podman-compose up -d
# or
docker compose up -d
```

### Run with Podman directly

```bash
podman run -d \
  --name ai-photo-search \
  --restart unless-stopped \
  -v ai_photo_index:/app/models \
  -e IMMICH_SERVER_URL=https://immich.your-server.com \
  -e IMMICH_API_KEY=your-api-key \
  ai-photo-search \
  --url https://immich.your-server.com \
  --api-key your-api-key \
  --output models/immich_index \
  --interval 300
```

### Environment variables

| Variable | Description |
|---|---|
| `IMMICH_SERVER_URL` | Immich server URL (e.g., `https://immich.local`) |
| `IMMICH_API_KEY` | Immich API key (recommended) |
| `IMMICH_EMAIL` | Immich login email (fallback) |
| `IMMICH_PASSWORD` | Immich password (fallback) |

### Run without Immich (index a folder directly)

```bash
# On the host (not in container)
python -m src.indexer.index --folder ~/Photos
python -m src.search.search --query "dog on a beach"
```

---

## Actual project structure

```
src/
├── hello_embedding.py    # Ticket 0001: PyTorch CLIP (dev/learning)
├── model/
│   ├── export_onnx.py    # Export vision encoder → ONNX
│   ├── export_text_onnx.py # Export text encoder → ONNX
│   ├── quantize.py       # fp32 → int8 quantization
│   ├── preprocess.py     # PIL+numpy image preprocessing
│   └── inference.py      # ONNX Runtime inference pipeline
├── indexer/
│   ├── store.py          # Vector store (numpy+json)
│   └── index.py          # Folder scanner + indexer
├── search/
│   ├── text_encoder.py   # Tokenizer + text ONNX inference
│   └── search.py         # Query → search → results CLI
├── faces/
│   └── detect.py         # OpenCV Haar cascade face detection
└── bridge/
    ├── immich.py         # Immich API client
    └── watcher.py        # Poll Immich + auto-index
models/                     # Tracked: tokenizer.json, visual_projection.npy
                            # Untracked (generated): *.onnx, index.*
docs/wayfinder/             # Project map & decision tickets
```

---

## Related

- [Immich](https://github.com/immich-app/immich) — Self-hosted photo management
- [CLIP](https://arxiv.org/abs/2103.00020) — Learning Transferable Visual Models From Natural Language Supervision
- [ONNX Runtime](https://onnxruntime.ai/) — Cross-platform inference engine