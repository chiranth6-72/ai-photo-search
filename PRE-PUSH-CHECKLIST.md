# Pre-push checklist

> Updated: all items resolved.

| # | What | Status |
|---|---|---|
| 1 | `detected_*.jpg` in `.gitignore` | ✅ Done |
| 2 | Test images (`test_*.jpg`, `sample_photos/`) ignored | ✅ Done |
| 3 | `src/server/app.py` (web UI) committed | ✅ Done |
| 4 | `LICENSE` (MIT) added | ✅ Done |
| 5 | `README.md` updated with accurate structure + Docker guide | ✅ Done |
| 6 | Dev artifacts (`TASK.md`, `PROGRESS.md`, `docs/wayfinder/`) kept | ✅ Kept intentionally |
| 7 | `.gitignore` patterns for benchmark results added | ✅ Done |
| 8 | `tokenizer.json` (3.5 MB) — large but needed | ✅ Acceptable |
| 9 | `visual_projection.npy` (1.6 MB) — large, regeneratable | ✅ Acceptable |
| 10 | Hardcoded local paths | ✅ None |
| 11 | API keys / secrets in code | ✅ None |
| 12 | Dockerfile | ✅ Multi-stage, tested |
| 13 | First-run experience | ✅ Error messages guide user |
| 14 | Bench result files removed from tracking | ✅ Done |

### To do before first push

1. Create the GitHub repository (`ai-photo-search`)
2. `git remote add origin git@github.com:<you>/ai-photo-search.git`
3. `git push -u origin master`

### Or push to an existing repo in this org

```bash
git remote add origin git@github.com:<org>/ai-photo-search.git
git push -u origin master
```