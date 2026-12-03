"""
compare.py
────────────────────────────────────────────
  Compare two benchmark runs side-by-side.

  Usage:
      python -m bench.compare --before bench_results_a.json --after bench_results_b.json
──────────────────────────────────────────────────────────────────
"""

import argparse
import json
from pathlib import Path


def _fmt(val: float, unit: str = "") -> str:
    if unit in ("ms", "MB"):
        return f"{val:>8.1f} {unit}"
    return f"{val:>8.3f}"


def _pct(a: float, b: float) -> str:
    if a == 0:
        return " (new)"
    change = (b - a) / a * 100
    sign = "🔺" if change > 0 else "🔻"
    return f" ({sign}{abs(change):.0f}%)"


def compare(results: list[dict]) -> None:
    """Print a side-by-side comparison of benchmark runs."""
    if len(results) < 2:
        print("Need at least 2 results to compare.")
        return

    a, b = results[0], results[-1]
    if len(results) > 2:
        [f"Run {i + 1}" for i in range(len(results))]

    print(f"\n{'─' * 80}")

    for mode_key, label in [
        ("speed", "Speed"),
        ("memory", "Memory"),
        ("quality", "Quality"),
    ]:
        if mode_key not in a or mode_key not in b:
            continue

        print(f"\n{label}")
        print(f"{'─' * 80}")

        ra, rb = a[mode_key], b[mode_key]

        for metric in ra:
            if metric in (
                "mode",
                "n_runs",
                "warmup",
                "image",
                "all_times_ms",
                "per_query",
            ):
                continue
            if metric not in rb:
                continue

            va = ra[metric]
            vb = rb[metric]

            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                unit = ""
                if "ms" in metric or "ms" in str(metric):
                    unit = "ms"
                elif "mb" in metric.lower():
                    unit = "MB"

                print(
                    f"  {metric:30s}  {_fmt(va, unit)}  {_fmt(vb, unit)}"
                    f"  {_pct(va, vb)}"
                )
            else:
                print(f"  {metric:30s}  {str(va)[:20]:>20s}  {str(vb)[:20]:>20s}")

    print(f"\n{'─' * 80}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two or more benchmark results"
    )
    parser.add_argument(
        "files", type=str, nargs="+", help="Benchmark JSON files (first = baseline)"
    )
    args = parser.parse_args()

    results = []
    for f in args.files:
        path = Path(f)
        if not path.is_file():
            print(f"[!] File not found: {f}")
            continue
        with open(path) as fh:
            results.append(json.load(fh))

    compare(results)


if __name__ == "__main__":
    main()
