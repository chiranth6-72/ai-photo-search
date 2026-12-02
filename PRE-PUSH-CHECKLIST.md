# Pre-push checklist

> Items to check before pushing `ai-photo-search` to GitHub.

| # | What | Status | Action |
|---|---|---|---|
| 1 | `detected_face.jpg` | ❌ Not in `.gitignore` | Add to `.gitignore` |
| 2 | `test_photo.jpg` `test_face.jpg` | ❌ Not in `.gitignore` | Add to `.gitignore` |
| 3 | `src/server/app.py` (web UI) | ❌ Not committed | Add + commit (Ticket 0006) |
| 4 | `LICENSE` | ❌ Missing | Add MIT license |
| 5 | `README.md` | ✅ Already updated | — |
| 6 | `TASK.md` `PROGRESS.md` `docs/wayfinder/` | ✅ Keep (shows process) | — |
| 7 | `.gitignore` patterns for output files | ❌ Missing | Add patterns |
| 8 | `models/tokenizer/tokenizer.json` (3.5 MB) | ⚠️ Large but OK | Keep (needed for search) |
| 9 | `models/visual_projection.npy` (1.6 MB) | ⚠️ Large, regeneratable | Keep for now |
| 10 | Hardcoded local paths | ✅ None found | — |
| 11 | API keys / secrets in code | ✅ None found | — |
| 12 | Dockerfile | ✅ Works as-is | — |
| 13 | First-run experience | ⚠️ Empty index on clone | Add startup message |
| 14 | `sample_photos/` | ❌ Not in `.gitignore` | Add to `.gitignore` |
| 15 | `__pycache__/` `.ruff_cache/` | ✅ Already ignored | — |