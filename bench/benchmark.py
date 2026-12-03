"""
benchmark.py
────────────────────────────────────────────
  Measure inference time, memory usage, and search quality.

  This is a supplementary tool — it lives alongside the app,
  not as part of it. Run it to verify an optimization actually
  helped before committing the change.

  Usage:
      python -m bench.benchmark --mode speed
      python -m bench.benchmark --mode memory
      python -m bench.benchmark --mode quality --index models/my_index
      python -m bench.benchmark --mode all
──────────────────────────────────────────────────────────────────
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

# ── Speed benchmark ─────────────────────────────────────────────


def bench_speed(n_runs: int = 10, warmup: int = 3) -> dict:
    """
    Time the vision inference pipeline over n_runs images.

    Uses the test_photo.jpg if available, or generates a random frame.
    """
    from src.model.inference import full_pipeline, load_model, load_projection_weights

    image_path = Path("test_photo.jpg")
    if not image_path.is_file():
        # Generate a random 640x480 test image
        from PIL import Image

        arr = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        Image.fromarray(arr).save("test_photo.jpg")

    print(f"[*] Speed benchmark: {n_runs} runs + {warmup} warmup")
    print(f"    Image: {image_path} ({image_path.stat().st_size / 1000:.0f} KB)")

    session = load_model("models/clip_vision_int8.onnx")
    proj = load_projection_weights("models/visual_projection.npy")

    # Warmup
    for _ in range(warmup):
        full_pipeline(session, proj, str(image_path))

    # Timed runs
    times = []
    for i in range(n_runs):
        t0 = time.perf_counter()
        full_pipeline(session, proj, str(image_path))
        t1 = time.perf_counter()
        elapsed = (t1 - t0) * 1000
        times.append(elapsed)

    times = np.array(times)
    results = {
        "mode": "speed",
        "n_runs": n_runs,
        "warmup": warmup,
        "image": str(image_path),
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "std_ms": float(np.std(times)),
        "p90_ms": float(np.percentile(times, 90)),
        "all_times_ms": times.round(1).tolist(),
    }

    print(f"\n  Mean:   {results['mean_ms']:8.1f} ms")
    print(f"  Median: {results['median_ms']:8.1f} ms")
    print(f"  Min:    {results['min_ms']:8.1f} ms")
    print(f"  Max:    {results['max_ms']:8.1f} ms")
    print(f"  Std:    {results['std_ms']:8.1f} ms")
    print(f"  P90:    {results['p90_ms']:8.1f} ms")

    return results


# ── Memory benchmark ────────────────────────────────────────────


def bench_memory() -> dict:
    """
    Measure peak RAM usage during inference.
    Requires psutil.
    """
    import psutil

    from src.model.inference import full_pipeline, load_model, load_projection_weights

    process = psutil.Process()

    # Baseline memory
    baseline = process.memory_info().rss

    # Load model
    session = load_model("models/clip_vision_int8.onnx")
    proj = load_projection_weights("models/visual_projection.npy")
    after_load = process.memory_info().rss

    # Run inference on a test image
    image_path = Path("test_photo.jpg")
    if image_path.is_file():
        full_pipeline(session, proj, str(image_path))

    after_infer = process.memory_info().rss

    results = {
        "mode": "memory",
        "baseline_mb": baseline / 1_000_000,
        "after_model_load_mb": after_load / 1_000_000,
        "after_inference_mb": after_infer / 1_000_000,
        "model_overhead_mb": (after_load - baseline) / 1_000_000,
        "peak_during_inference_mb": (after_infer - baseline) / 1_000_000,
    }

    print(f"\n  Baseline:          {results['baseline_mb']:8.1f} MB")
    print(f"  After model load:  {results['after_model_load_mb']:8.1f} MB")
    print(f"  After inference:   {results['after_inference_mb']:8.1f} MB")
    print(f"  Model overhead:    {results['model_overhead_mb']:8.1f} MB")
    print(f"  Peak (inference):  {results['peak_during_inference_mb']:8.1f} MB")

    return results


# ── Quality benchmark ───────────────────────────────────────────


def bench_quality(
    index_path: str,
    queries_path: str,
) -> dict:
    """
    Measure search quality on a known set of query → expected result pairs.

    queries.json format:
        [
            {"query": "dog on a beach", "expected": ["photo_001.jpg", "photo_002.jpg"]},
            {"query": "birthday cake",  "expected": ["photo_005.jpg"]}
        ]
    """
    from src.search.search import search as run_search

    queries_file = Path(queries_path)
    if not queries_file.is_file():
        return {"error": f"Queries file not found: {queries_path}"}

    with open(queries_file) as f:
        queries = json.load(f)

    print(f"[*] Quality benchmark: {len(queries)} queries")
    print(f"    Index: {index_path}")

    total_recall_at_1 = 0
    total_recall_at_5 = 0
    total_queries = 0
    results = []

    for q in queries:
        query_text = q["query"]
        expected = set(q["expected"])

        result_paths = run_search(
            query=query_text, index_path=index_path, k=10, show=True
        )
        top_1 = set()
        top_5 = set()
        if result_paths:
            top_1 = {result_paths[0][0]} if len(result_paths) > 0 else set()
            top_5 = {r[0] for r in result_paths[:5]} if len(result_paths) > 0 else set()

        rec1 = len(expected & top_1) / len(expected) if expected else 0
        rec5 = len(expected & top_5) / len(expected) if expected else 0
        total_recall_at_1 += rec1
        total_recall_at_5 += rec5
        total_queries += 1

        results.append(
            {
                "query": query_text,
                "expected": list(expected),
                "recall_at_1": round(rec1, 3),
                "recall_at_5": round(rec5, 3),
                "top_result": next(iter(top_1)) if top_1 else None,
            }
        )

    avg_rec1 = total_recall_at_1 / total_queries if total_queries else 0
    avg_rec5 = total_recall_at_5 / total_queries if total_queries else 0

    print(f"\n  Recall@1: {avg_rec1:.1%}")
    print(f"  Recall@5: {avg_rec5:.1%}")

    return {
        "mode": "quality",
        "index": index_path,
        "n_queries": total_queries,
        "avg_recall_at_1": round(avg_rec1, 3),
        "avg_recall_at_5": round(avg_rec5, 3),
        "per_query": results,
    }


# ── Runner ──────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ai-photo-search")
    parser.add_argument(
        "--mode",
        type=str,
        default="speed",
        choices=["speed", "memory", "quality", "all"],
    )
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--index", type=str, default="models/index")
    parser.add_argument("--queries", type=str, default="bench/queries.json")
    parser.add_argument(
        "--save", type=str, default=None, help="Save results to JSON file"
    )
    args = parser.parse_args()

    results = {}

    if args.mode in ("speed", "all"):
        print("=" * 60)
        print("Speed benchmark")
        print("=" * 60)
        results["speed"] = bench_speed(args.runs)

    if args.mode in ("memory", "all"):
        print("\n" + "=" * 60)
        print("Memory benchmark")
        print("=" * 60)
        results["memory"] = bench_memory()

    if args.mode in ("quality", "all"):
        print("\n" + "=" * 60)
        print("Quality benchmark")
        print("=" * 60)
        results["quality"] = bench_quality(args.index, args.queries)

    if args.save:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n[OK] Results saved to {out_path}")


if __name__ == "__main__":
    main()
