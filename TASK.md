# Task — ai-photo-search

> What I'm working on right now. Updated each session.

## Current

| | |
|---|---|
| **Ticket** | [#0003 — Build index + search](./docs/wayfinder/tickets/0003-build-index-search.md) |
| **Module** | `src/indexer/` + `src/search/` + `src/model/export_text_onnx.py` |
| **Status** | ✅ Complete |
| **Goal** | Index a folder of photos, search by natural language, return ranked results |

## Next

| Ticket | Module | Status |
|---|---|---|
| 0004 — Face detection with ONNX | `src/faces/` | ⏳ Queued |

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