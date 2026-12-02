"""
index.py
────────────────────────────────────────────
  Scan a folder of photos, generate CLIP embeddings,
  and save them to a searchable index.

  Usage:
      python src/indexer/index.py --folder ~/Photos
      python src/indexer/index.py --folder ~/Photos --output models/my_index
      python src/indexer/index.py --folder ~/Photos --resume  (skip already indexed)
──────────────────────────────────────────────────────────────────
"""

import argparse
import time
from pathlib import Path

from src.indexer.store import EmbeddingStore
from src.model.inference import full_pipeline, load_model, load_projection_weights

# Supported image extensions
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}

# Default output index path
_DEFAULT_OUTPUT = Path("models/index")


def find_photos(folder: str, recursive: bool = True) -> list[Path]:
    """Find all image files in a folder (non-recursive by default)."""
    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise NotADirectoryError(f"Folder not found: {folder}")

    if recursive:
        files = sorted(folder_path.rglob("*"))
    else:
        files = sorted(folder_path.glob("*"))

    photos = [f for f in files if f.suffix.lower() in _IMAGE_EXTENSIONS]
    print(f"[*] Found {len(photos)} photos in {folder}")
    return photos


def index_photos(
    folder: str,
    output_path: str,
    model_path: str,
    projection_path: str,
    resume: bool = False,
) -> None:
    """
    Scan folder, embed each photo, save index.
    """
    # Load existing index if resuming
    if resume:
        try:
            store = EmbeddingStore.load(output_path)
            indexed_paths = set(store.paths)
            print(f"[*] Resuming with {len(indexed_paths)} already indexed")
        except FileNotFoundError:
            print("[*] No existing index found, starting fresh")
            store = EmbeddingStore()
            indexed_paths = set()
    else:
        store = EmbeddingStore()
        indexed_paths = set()

    # Load ONNX model + projection weights
    print(f"[*] Loading vision model: {model_path}")
    session = load_model(str(model_path))
    proj_weights = load_projection_weights(str(projection_path))

    # Find photos
    photos = find_photos(folder)

    # Filter out already-indexed photos
    to_index = [p for p in photos if str(p) not in indexed_paths]
    skipped = len(photos) - len(to_index)
    if skipped:
        print(f"[*] Skipping {skipped} already-indexed photos")

    if not to_index:
        print("[*] Nothing new to index.")
        if store.size() > 0:
            store.save(output_path)
        return

    # Index
    print(f"[*] Indexing {len(to_index)} photos ...")
    t_start = time.time()

    for i, photo_path in enumerate(to_index):
        try:
            t0 = time.time()
            embedding = full_pipeline(session, proj_weights, str(photo_path))
            elapsed = time.time() - t0

            store.add(str(photo_path), embedding)

            if (i + 1) % 10 == 0 or i == 0:
                print(
                    f"    [{i + 1}/{len(to_index)}] {photo_path.name}  "
                    f"({elapsed * 1000:.0f} ms)"
                )

        except Exception as e:  # noqa: BLE001  intentional — skip corrupt images
            print(f"    [!] Skipping {photo_path.name}: {e}")

    # Save
    t_elapsed = time.time() - t_start
    store.save(output_path)
    print(
        f"[*] Indexed {len(to_index)} photos in {t_elapsed:.1f}s "
        f"({t_elapsed / len(to_index) * 1000:.0f} ms/photo avg)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index a folder of photos for semantic search"
    )
    parser.add_argument(
        "--folder", "-f", type=str, required=True, help="Folder containing photos"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(_DEFAULT_OUTPUT),
        help="Output index path (without extension)",
    )
    parser.add_argument("--model", type=str, default="models/clip_vision_int8.onnx")
    parser.add_argument(
        "--projection", type=str, default="models/visual_projection.npy"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-indexed photos (loads existing index)",
    )
    args = parser.parse_args()

    index_photos(
        folder=args.folder,
        output_path=args.output,
        model_path=args.model,
        projection_path=args.projection,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
