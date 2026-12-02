---
type: task
status: closed
labels: wayfinder:task
resolved: 2025-12-02
---

## Question

A lightweight web UI for search queries and face labeling. Minimal — just enough to use the system without the CLI.

### Why this ticket exists

CLI is fine for development, but a search tool needs a UI for everyday use. Type a query, see photo thumbnails, click to view.

### Deliverables

1. `src/server/app.py` — Simple FastAPI/Flask app serving:
   - `GET /` — search form
   - `GET /search?q=...` — results page with thumbnails
2. A static HTML page that queries the API and displays results
3. (Stretch) Face labeling page: "Who is this?" with input for name

### What we'll learn

- Serving static files and simple API endpoints from Python
- Displaying photo thumbnails efficiently (no full-res images on the search page)
- Basic UX: empty state, loading, results

### Notes

- Keep it minimal. No JS framework. One HTML page with HTMX or vanilla fetch.
- The content is a homelab LAN app, not a public website.
- Face labeling UI is placeholder — return to once face recognition is built.

### Blocked by

0005 — Immich integration (need the search API first)