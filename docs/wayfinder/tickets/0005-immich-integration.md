---
type: task
status: closed
labels: wayfinder:task
resolved: 2025-12-02
---

## Question

Connect the indexing + search pipeline to Immich. When a new photo is uploaded to Immich, auto-index it. Provide search results via a lightweight API.

### Why this ticket exists

Immich is the primary integration target. The plugin should feel like a natural extension of Immich, not a separate tool. This makes it practical for everyday use.

### Deliverables

1. `src/bridge/immich.py` — API client for Immich (list photos, get photo file, webhook registration)
2. `src/bridge/watcher.py` — Poll Immich API for new/changed photos, trigger indexing
3. `src/server/search_api.py` — Minimal HTTP endpoint: `GET /search?q=dog on beach` → return photo IDs/URLs

### What we'll learn

- Immich's REST API (it's well documented)
- Polling vs webhooks (Immich supports webhooks for upload events)
- Keeping the index in sync (detect deleted/renamed photos)

### Blocked by

0003 — Build index + search (need the indexer before connecting it to Immich)