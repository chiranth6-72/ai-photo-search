"""
search.py
────────────────────────────────────────────
  Search an indexed photo collection by natural language.

  Usage:
      python src/search/search.py --query "dog on a beach"
      python src/search/search.py --query "dog on a beach" --index models/index
      python src/search/search.py --query "birthday cake" --k 20 --show
──────────────────────────────────────────────────────────────────
"""

import argparse
import time
from pathlib import Path

import numpy as np

from src.indexer.store import EmbeddingStore
from src.search.text_encoder import TextEncoder


_DEFAULT_INDEX = "models/index"


def search(
    query: str,
    index_path: str,
    k: int = 10,
    show: bool = False,
) -> list[tuple[str, float]]:
    """
    Run a semantic search query against an indexed photo collection.

    Returns list of (photo_path, similarity_score).
    """
    # Load the index
    store = EmbeddingStore.load(index_path)
    print(f"[*] Index contains {store.size()} photos")

    # Encode the query
    print(f"[*] Encoding query: \"{query}\"")
    enc = TextEncoder()
    t0 = time.time()
    query_emb = enc.encode(query)
    t1 = time.time()
    print(f"    Text encoding: {(t1 - t0) * 1000:.0f} ms")

    # Search
    print(f"[*] Searching ...")
    t0 = time.time()
    results = store.search(query_emb, k=k)
    t1 = time.time()
    print(f"    Search: {(t1 - t0) * 1000:.0f} ms")

    return results


def print_results(results: list[tuple[str, float]], k: int = 10) -> None:
    """Pretty-print search results."""
    line = "-" * 70
    print(f"\n{line}")
    print(f"Top-{min(k, len(results))} results")
    print(f"{line}")

    max_path_len = max(len(Path(r[0]).name) for r in results) if results else 0

    for i, (path, score) in enumerate(results):
        name = Path(path).name
        sim_pct = score * 100
        bar_len = int(score * 30)
        bar = "#" * bar_len + "." * (30 - bar_len)
        print(f"  {i+1:2d}.  {name:{max_path_len}}  {bar}  {sim_pct:.1f}%")

    print(f"{line}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search indexed photos by natural language"
    )
    parser.add_argument("--query", "-q", type=str, required=True,
                        help="Search query (e.g., 'dog on a beach')")
    parser.add_argument("--index", "-i", type=str, default=_DEFAULT_INDEX,
                        help="Index path (without extension)")
    parser.add_argument("--k", type=int, default=10,
                        help="Number of results to return")
    parser.add_argument("--show", "-s", action="store_true",
                        help="Display results immediately (no TUI)")
    args = parser.parse_args()

    results = search(
        query=args.query,
        index_path=args.index,
        k=args.k,
        show=args.show,
    )

    print_results(results, k=args.k)

    # Show file paths (useful for piping)
    if args.show:
        print("File paths:")
        for path, score in results:
            print(f"  {path}  ({score:.3f})")


if __name__ == "__main__":
    main()