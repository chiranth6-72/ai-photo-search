# Task — ai-photo-search

> What I'm working on right now. Updated each session.

## Current

| | |
|---|---|
| **Ticket** | Post-ticket workflow | |
| **Lint check** | ✅ `ruff check src/` | all clean |
| **Format** | ✅ `ruff format src/` | 10 files reformatted |
| **Status** | ✅ Ready for next ticket |

## Current

| | |
|---|---|
| **Ticket** | [#0004 — Face detection with ONNX](./docs/wayfinder/tickets/0004-face-detection-lightweight.md) |
| **Module** | `src/faces/` |
| **Status** | ⏳ Queued |
| **Goal** | Detect faces in photos using a lightweight ONNX model |

## Project structure

```
ai-photo-search/
├── src/
│   ├── hello_embedding.py   ← Ticket 0001 (dev learning)
│   ├── model/               ← ONNX models + inference
│   ├── indexer/             ← Index + store
│   ├── search/              ← Query + search
│   └── faces/               ← (up next)
├── bench/                   ← (future: Ticket 0007)
├── models/                  ← Weights + tokenizer
├── ruff.toml                ← linter config
├── TASK.md
├── PROGRESS.md
└── README.md
```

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