# Task — ai-photo-search

> What I'm working on right now. Updated each session.

## Current

| | |
|---|---|
| **Ticket** | [#0002 — Export CLIP to ONNX + int8 quantize](./docs/wayfinder/tickets/0002-export-clip-to-onnx.md) |
| **Module** | `src/model/export_onnx.py`, `src/model/quantize.py`, `src/model/inference.py`, `src/model/preprocess.py` |
| **Status** | ✅ Complete |
| **Goal** | Export CLIP vision encoder to ONNX, quantize to int8, run inference with ONNX Runtime |

## Next

| Ticket | Module | Status |
|---|---|---|
| 0003 — Build index + search | `src/indexer/` + `src/search/` | ⏳ Queued |

## Upcoming (in order)

| # | Module | Blocked by |
|---|---|---|
| 0003 | `src/indexer/` + `src/search/` — Build index + semantic search | 0002 |
| 0004 | `src/faces/` — Face detection with lightweight ONNX model | 0003 |
| 0005 | `src/bridge/` — Immich integration | 0003 |
| 0006 | `src/server/` — Search + labeling web UI | 0005 |
| 0007 | `bench/` — Benchmarking suite | None (parallel) |

## Project structure

```
ai-photo-search/
├── src/
│   ├── hello_embedding.py   ← Done (Ticket 0001, PyTorch dev path)
│   ├── model/               ← ONNX models + export/inference (Ticket 0002)
│   ├── indexer/             ← Photo indexing pipeline (Ticket 0003)
│   ├── search/              ← Semantic search (Ticket 0003)
│   ├── faces/               ← Face detection + recognition (Ticket 0004)
│   ├── bridge/              ← Immich integration (Ticket 0005)
│   └── server/              ← Web UI (Ticket 0006)
├── bench/                   ← Benchmarking tools (Ticket 0007)
├── models/                  ← Downloaded weights (gitignored)
├── tests/
├── docs/
│   ├── wayfinder/           ← Project map & decision tickets
│   └── adr/                 ← Architecture Decision Records
├── TASK.md                  ← ← this file
├── PROGRESS.md              ← Progress log
└── README.md
```