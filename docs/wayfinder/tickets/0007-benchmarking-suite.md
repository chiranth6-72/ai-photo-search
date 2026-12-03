---
type: task
status: closed
labels: wayfinder:task
resolved: 2025-12-02
---

## Question

Build a benchmarking utility that measures inference time, RAM usage, and search quality. This is a **supplementary tool** — it lives alongside the main app and helps make informed decisions about performance vs quality trade-offs.

### Why this ticket exists

- Every optimization (quantization, model swap, batch size change) needs a **before and after** measurement
- Without measurement, you're guessing whether an optimization actually helped
- This tool answers: "Does the new model find the same photos? How much faster? How much RAM?"

### Deliverables

1. `bench/benchmark.py` — Main benchmarking harness:
   - **Speed:** Time to load model + encode N images (wall clock and per-image)
   - **Memory:** Peak RAM usage during indexing (using `psutil` or `/proc/self/status`)
   - **Search quality:** Given a set of known query → expected result pairs, measure Top-1/5/10 recall

2. `bench/compare.py` — Compare two runs side-by-side:
   ```
   Model A (fp32)        Model B (int8)
   ─────────────────     ─────────────────
   450 ms/image          390 ms/image    🔻 13% faster
   340 MB disk            85 MB disk     🔻 75% smaller
   620 MB RAM            210 MB RAM     🔻 66% lighter
   Recall@5: 94.2%       93.8%         🔻 0.4% (acceptable)
   ```

3. `bench/queries.json` — A small set of test queries with expected photo IDs for quality measurement

### What we'll learn

- Profiling Python memory usage (it's trickier than you'd think)
- Meaningful benchmarking (warm-up runs, measuring without distortion)
- Trade-offs in ML deployment (accuracy vs size vs speed)

### Notes

- Run benchmarks on the **target hardware** (the homelab), not the dev machine
- Start simple: wall time + file size. Add memory and quality over time.
- This ticket is **non-blocking** — it can be worked in parallel with tickets 0002-0006
- The `bench/` directory lives at the project root, separate from `src/`

### Blocked by

None — can run against any model version at any time.