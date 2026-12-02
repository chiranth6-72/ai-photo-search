# Wayfinder Map: ai-photo-search

## Destination

A **lightweight, self-hosted AI plugin** that adds semantic search and face labeling to a private photo library — designed to run on an **old homelab server** (basic CPU, low RAM, no GPU). The MVP is a working app you can point at a folder of photos, search by natural language, and label faces, with Immich as primary integration target. The map ends when the MVP is built and a roadmap for future improvements is written.

## Notes

- **Low-resource target.** Must run on old PC hardware — basic CPU (no AVX requirement), 4-8 GB RAM, possibly HDD. This drives every decision after Ticket 0001.
- **Dev vs prod split.** Ticket 0001 used PyTorch (learning). Everything after targets ONNX Runtime + int8 quantization for the production path.
- **Quality-first within resource budget.** Start with CLIP ViT-B/32 quantized to int8 (85 MB, negligible quality loss). Only shrink the architecture if that's still too heavy.
- **Learn by measuring.** Every optimization is backed by a benchmark before-and-after. Ticket 0007 builds the benchmarking utility.
- **Learning project.** Tickets sized for an evening or weekend. Code is documented for someone reading over your shoulder.
- **Skills to consult:** domain-modeling (when sharpening terms), ponytail (when deciding between options, choose simplest).

## Decisions so far

<!-- the index: one line per closed ticket -->

- [0001 — Hello, Embedding](./tickets/0001-hello-embedding.md): CLIP ViT-B/32 vision encoder is 768-d. Visual_projection (768→512) is needed for correct cross-modal search. Was missed in 0001, caught in 0002.
- [0002 — Export CLIP to ONNX + int8 quantize](./tickets/0002-export-clip-to-onnx.md): Vision encoder exported to ONNX (334 MB fp32 → 84 MB int8, 4× compression). Inference uses ONNX Runtime (no PyTorch). Projection + L2 norm in numpy post-processing.
- [0003 — Build index + semantic search](./tickets/0003-build-index-search.md): Full indexing pipeline + search CLI. Text encoder exported to ONNX (255 MB → 65 MB). Tokenizer saved as standalone JSON. Simple numpy-based vector store.
- [0004 — Face detection](./tickets/0004-face-detection-lightweight.md): OpenCV Haar cascade.
- [0005 — Immich integration + Docker](./tickets/0005-immich-integration.md): Immich API client + watcher + Dockerfile + deployment guide.
- [0006 — Search web UI](./tickets/0006-search-web-ui.md): FastAPI web UI with search, photo serving, dark mode.

## Frontier (open tickets)

- [0007 — Benchmarking suite](./tickets/0007-benchmarking-suite.md): Measure speed, memory, search quality.

## MVP wireframe complete

Tickets 0001–0006 form the MVP wireframe. The project can:
- Index photos from a folder → semantic search
- Index photos from Immich → semantic search
- Detect faces in photos
- Run as a Docker/Podman container

Roadmap beyond the MVP: face labeling workflow, benchmarking suite, performance optimizations.
- [0006 — Search + labeling web UI](./tickets/0006-search-web-ui.md): Minimal web UI.
- [0007 — Benchmarking suite](./tickets/0007-benchmarking-suite.md): Measure speed, memory, search quality.
- [0003 — Build index + semantic search](./tickets/0003-build-index-search.md): Index a folder of photos (ONNX-based), search with text queries, return ranked results.
- [0004 — Face detection with lightweight ONNX model](./tickets/0004-face-detection-lightweight.md): Detect faces using a small ONNX model.
- [0005 — Immich integration](./tickets/0005-immich-integration.md): Poll Immich API for new photos, auto-index them.
- [0006 — Search + labeling web UI](./tickets/0006-search-web-ui.md): Minimal web UI for search queries and face labeling.
- [0007 — Benchmarking suite](./tickets/0007-benchmarking-suite.md): Utility tools to measure inference time, RAM usage, and search quality. Run before/after any optimization.

## Not yet specified

- **Face labeling workflow.** After detection, what does the "who is this?" UX look like? Hard to design until face detection works.
- **Deployment packaging.** Docker Compose? pip package? systemd service? Too early.
- **Multi-user.** Immich supports multiple users. Not needed for MVP.
- **Persistent indexing queue.** Watching a folder for new photos and processing incrementally.
- **Model download strategy.** Download on first run vs bundle? The homelab may not have internet.

## Out of scope

- **Mobile app.** Web UI only.
- **Video search.** Photos only.
- **Object detection / OCR.** CLIP covers "dog on beach". Fine-grained detection is not the goal.
- **Cloud AI fallback.** Everything runs locally. No external API calls.
- **Real-time processing.** The indexer is a background batch job. Sub-second inference is not required.