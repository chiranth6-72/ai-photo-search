---
type: task
status: closed
labels: wayfinder:task
resolved: 2025-12-02
---

## Question

Build the indexing pipeline and search loop using ONNX Runtime for inference. Given a folder of photos, generate embeddings and support natural language queries.

### Why this ticket exists

This is the core feature: point at a folder of photos, type "dog on a beach", get results. It ties together the ONNX model (0002) with a simple vector store and a CLI interface.

### Deliverables

1. `src/indexer/index.py` — Scan folder → run ONNX vision encoder → store embeddings
2. `src/indexer/store.py` — Simple vector store (numpy array + file map; no DB dependency yet)
3. `src/search/query.py` — Accept text query → run ONNX text encoder → cosine similarity → ranked results
4. Demo: `python search.py --folder ~/Photos --query "mountain sunset"`

### What we'll learn

- Building a vector index from scratch (flat file, no dependencies)
- Cosine similarity search across thousands of vectors
- The text encoder half of CLIP (needs ONNX export too — or do we defer?)
- Batch processing (slow but works on old hardware)

### Notes

- Start with **flat file store** (pickle + numpy). No FAISS, no SQLite, no pgvector.
- The text encoder also needs ONNX export — this ticket should handle both vision and text.
- Performance at 1K photos is fine; 10K+ is a future concern.

### Blocked by

0002 — Export CLIP to ONNX (need the ONNX vision encoder first)