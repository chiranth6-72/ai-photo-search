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

## Tech decisions so far

*(These will harden into ADRs as decisions are made.)*

| Decision | Status | Rationale |
|---|---|---|
| Python for ML pipeline | Likely | Ecosystem for ONNX, transformers, torch |
| ONNX Runtime for inference | Exploring | Lighter than PyTorch at inference |
| MobileCLIP for semantic search | Candidate | 6M params vs CLIP's 63M — true lightweight |

---

## Related

- [Immich](https://github.com/immich-app/immich) — Self-hosted photo management
- [CLIP](https://arxiv.org/abs/2103.00020) — Learning Transferable Visual Models From Natural Language Supervision
- [MobileCLIP](https://arxiv.org/abs/2311.17049) — Efficient vision-language models for on-device use
- [ArcFace](https://arxiv.org/abs/1801.07698) — Additive Angular Margin Loss for Deep Face Recognition