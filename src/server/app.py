"""
app.py
────────────────────────────────────────────
  Minimal web UI for searching and labeling your photo library.

  Usage:
      uvicorn src.server.app:app --host 0.0.0.0 --port 8000
      # or
      python -m src.server.app

  Then open http://localhost:8000 in your browser.
──────────────────────────────────────────────────────────────────
"""

import argparse
import os
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from src.indexer.store import EmbeddingStore

app = FastAPI(title="ai-photo-search")

# ── Configuration ───────────────────────────────────────────────
_INDEX_PATH = "models/index"
_PHOTOS_BASE = ""  # base path for photo files on disk

# In-memory cache for the index
_store: EmbeddingStore | None = None


def get_store() -> EmbeddingStore:
    global _store
    if _store is None:
        try:
            _store = EmbeddingStore.load(_INDEX_PATH)
        except FileNotFoundError:
            _store = EmbeddingStore()
    return _store


# ── HTML page ───────────────────────────────────────────────────

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Photo Search</title>
<style>
  *, *::before, *::after { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0; padding: 24px; background: #f5f5f5; color: #222;
  }
  h1 { font-size: 1.4rem; margin: 0 0 12px; color: #444; }
  .search-box { display: flex; gap: 8px; margin-bottom: 24px; }
  .search-box input {
    flex: 1; padding: 10px 14px; font-size: 1rem; border: 1px solid #ccc;
    border-radius: 8px; outline: none;
  }
  .search-box input:focus { border-color: #4a9; box-shadow: 0 0 0 2px rgba(68,170,153,.2); }
  .search-box button {
    padding: 10px 20px; font-size: 1rem; background: #4a9; color: #fff;
    border: none; border-radius: 8px; cursor: pointer;
  }
  .search-box button:hover { background: #3a8; }
  .stats { font-size: .85rem; color: #777; margin-bottom: 16px; }
  .results { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px,1fr)); gap: 16px; }
  .card {
    background: #fff; border-radius: 10px; overflow: hidden; box-shadow: 0 2px 6px rgba(0,0,0,.08);
    cursor: pointer; transition: transform .15s, box-shadow .15s;
  }
  .card:hover { transform: translateY(-2px); box-shadow: 0 4px 12px rgba(0,0,0,.12); }
  .card img { display: block; width: 100%; aspect-ratio: 4/3; object-fit: cover; }
  .card .label {
    padding: 8px 12px; font-size: .8rem; color: #555; white-space: nowrap;
    overflow: hidden; text-overflow: ellipsis;
  }
  .card .score {
    float: right; font-size: .75rem; color: #999;
  }
  .empty { text-align: center; padding: 60px 20px; color: #999; }
  .empty strong { font-size: 1.2rem; }
  .error { color: #c33; padding: 12px; background: #fee; border-radius: 8px; }
  .loading { text-align: center; padding: 40px; color: #aaa; }
  @media (prefers-color-scheme: dark) {
    body { background: #1e1e1e; color: #ddd; }
    .search-box input { background: #333; color: #ddd; border-color: #555; }
    .card { background: #2a2a2a; }
    .card .label { color: #aaa; }
    .empty { color: #666; }
  }
</style>
</head>
<body>
<h1>&#x1F50D; Photo Search</h1>
<div class="search-box">
  <input type="text" id="q" placeholder="Search photos by description..." autofocus>
  <button onclick="search()">Search</button>
</div>
<div class="stats" id="stats">Index loaded. Type a query to start.</div>
<div class="loading" id="loading" style="display:none">Searching...</div>
<div id="results"></div>
<div class="empty" id="empty" style="display:none">
  <strong>No results</strong><br><span>Try a different query.</span>
</div>

<script>
const API = "";

async function search() {
  const q = document.getElementById("q").value.trim();
  if (!q) return;

  document.getElementById("loading").style.display = "block";
  document.getElementById("results").innerHTML = "";
  document.getElementById("empty").style.display = "none";

  try {
    const resp = await fetch(API + "/search?q=" + encodeURIComponent(q));
    const data = await resp.json();

    document.getElementById("loading").style.display = "none";

    if (data.error) {
      document.getElementById("results").innerHTML =
        '<div class="error">' + data.error + "</div>";
      return;
    }

    const div = document.getElementById("results");
    const stats = document.getElementById("stats");

    if (data.results.length === 0) {
      document.getElementById("empty").style.display = "block";
      stats.textContent = '0 results for "' + q + '"';
      return;
    }

    stats.textContent = data.results.length + ' results for "' + q + '" ('
      + data.time_ms + ' ms)';

    const html = data.results.map(r => {
      const pct = Math.round(r.score * 100);
      const name = r.name;
      const imgPath = API + "/photo?path=" + encodeURIComponent(r.path);
      return '<div class="card" onclick="window.open(\'' + imgPath + '\', \'_blank\')">'
        + '<img src="' + imgPath + '" loading="lazy" alt="' + name + '">'
        + '<div class="label">' + name + '<span class="score">' + pct + '%</span></div>'
        + "</div>";
    }).join("");
    div.innerHTML = html;
  } catch (err) {
    document.getElementById("loading").style.display = "none";
    document.getElementById("results").innerHTML =
      '<div class="error">Error: ' + err.message + "</div>";
  }
}

document.getElementById("q").addEventListener("keydown", e => {
  if (e.key === "Enter") search();
});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


@app.get("/search")
def search_endpoint(q: str = Query(...), k: int = Query(10)):
    """Search endpoint — returns JSON with ranked results."""
    import time

    store = get_store()
    if store.size() == 0:
        return JSONResponse(
            {
                "error": "Index is empty. Run src/indexer/index.py first, "
                "or connect to Immich via src/bridge/watcher.py."
            }
        )

    try:
        from src.search.text_encoder import TextEncoder

        enc = TextEncoder()

        t0 = time.time()
        query_emb = enc.encode(q)
        results = store.search(query_emb, k=k)
        t1 = time.time()

        return JSONResponse(
            {
                "query": q,
                "time_ms": round((t1 - t0) * 1000),
                "results": [
                    {
                        "path": r[0],
                        "name": Path(r[0]).name,
                        "score": round(r[1], 4),
                    }
                    for r in results
                ],
            }
        )
    except Exception as e:  # noqa: BLE001  return error as JSON
        return JSONResponse({"error": str(e)})


@app.get("/photo")
def serve_photo(path: str = Query(...)):
    """Serve a photo file by its filesystem path."""
    if not os.path.isfile(path):
        return JSONResponse({"error": "File not found"}, status_code=404)
    return FileResponse(path)


# ── CLI entry point ─────────────────────────────────────────────


def main() -> None:
    global _INDEX_PATH, _PHOTOS_BASE
    parser = argparse.ArgumentParser(description="Start the web UI")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--index", type=str, default="models/index")
    parser.add_argument(
        "--photos", type=str, default="", help="Base path for photo files"
    )
    args = parser.parse_args()
    _INDEX_PATH = args.index
    _PHOTOS_BASE = args.photos

    import uvicorn

    print(f"[*] Photo Search UI: http://{args.host}:{args.port}")
    print(f"    Index: {_INDEX_PATH}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
