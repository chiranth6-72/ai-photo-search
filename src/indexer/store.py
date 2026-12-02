"""
store.py
────────────────────────────────────────────
  A simple, dependency-free vector store.

  Stores embeddings in a numpy array and file paths in a JSON list.
  Search is brute-force dot product (fast enough for <100K photos).

  No FAISS, no SQLite, no vector database — only numpy + json.

  Usage:
      store = EmbeddingStore()
      store.add("photo.jpg", embedding_vector)   # add one
      results = store.search(query_embedding, k=5)  # search
      store.save("models/index")                   # persist
      store = EmbeddingStore.load("models/index")   # restore
──────────────────────────────────────────────────────────────────
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np


class EmbeddingStore:
    """
    In-memory vector store.

    All embeddings are L2-normalized, so cosine similarity = dot product.
    """

    def __init__(self):
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.paths: list[str] = []

    def add(self, photo_path: str, embedding: np.ndarray) -> None:
        """Add a single embedding + its photo path."""
        if self.embeddings.size == 0:
            self.embeddings = embedding.reshape(1, -1)
        else:
            self.embeddings = np.vstack([self.embeddings, embedding.reshape(1, -1)])
        self.paths.append(photo_path)

    def size(self) -> int:
        """Number of indexed photos."""
        return len(self.paths)

    def search(
        self, query_embedding: np.ndarray, k: int = 10
    ) -> list[tuple[str, float]]:
        """
        Search for the top-k most similar photos.

        Returns list of (photo_path, cosine_similarity), sorted by
        similarity descending.
        """
        if self.size() == 0:
            return []

        k = min(k, self.size())

        # Dot product = cosine similarity (both embeddings are normalized)
        scores = self.embeddings @ query_embedding.flatten()

        # Get top-k indices
        top_indices = np.argsort(scores)[-k:][::-1]

        return [(self.paths[i], float(scores[i])) for i in top_indices]

    def save(self, path: str) -> None:
        """Persist to disk as .npy + .json files."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Save embeddings as numpy file
        np.save(str(save_path.with_suffix(".npy")), self.embeddings)

        # Save paths as JSON
        with open(save_path.with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump(self.paths, f, ensure_ascii=False)

        print(f"[OK] Saved {self.size()} embeddings to {save_path}.npy + .json")

    @classmethod
    def load(cls, path: str) -> "EmbeddingStore":
        """Load from disk."""
        load_path = Path(path)
        npy_path = load_path.with_suffix(".npy")
        json_path = load_path.with_suffix(".json")

        if not npy_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(
                f"Index not found. Run src/indexer/index.py first."
            )

        store = cls()
        store.embeddings = np.load(str(npy_path))
        with open(json_path, "r", encoding="utf-8") as f:
            store.paths = json.load(f)

        print(f"[OK] Loaded {store.size()} embeddings from {npy_path}")
        return store


# ── Quick test ──────────────────────────────────────────────────

if __name__ == "__main__":
    store = EmbeddingStore()

    # Add some random embeddings
    for i in range(10):
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        store.add(f"photo_{i}.jpg", emb)

    print(f"Stored {store.size()} embeddings")

    # Search
    query = np.random.randn(512).astype(np.float32)
    query = query / np.linalg.norm(query)
    results = store.search(query, k=3)
    print(f"Top-3 results:")
    for path, score in results:
        print(f"  {path}: {score:.4f}")

    # Save and reload
    store.save("models/test_index")
    store2 = EmbeddingStore.load("models/test_index")
    print(f"Reloaded {store2.size()} embeddings: {'OK' if store2.size() == 10 else 'FAIL'}")

    # Cleanup
    import os
    os.remove("models/test_index.npy")
    os.remove("models/test_index.json")