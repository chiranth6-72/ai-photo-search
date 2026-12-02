"""
watcher.py
────────────────────────────────────────────
  Watch an Immich library for new photos and auto-index them.

  Polls Immich periodically, downloads new photos, runs them
  through the vision encoder, and adds embeddings to the index.

  Usage:
      python -m src.bridge.watcher --url https://immich.mydomain.com --api-key abc123
      python -m src.bridge.watcher --url https://immich.mydomain.com --email user@x.com
      python -m src.bridge.watcher --url https://immich.mydomain.com --api-key abc123 \\
                                   --interval 300     # poll every 5 min
                                   --output models/immich_index
──────────────────────────────────────────────────────────────────
"""

import argparse
import os
import tempfile
import time

from src.bridge.immich import ImmichClient
from src.indexer.store import EmbeddingStore
from src.model.inference import (
    full_pipeline,
    load_model,
    load_projection_weights,
)

_DEFAULT_INTERVAL = 300  # seconds between polls
_DEFAULT_OUTPUT = "models/immich_index"


def index_new_photos(
    client: ImmichClient,
    store_path: str,
    model_path: str,
    projection_path: str,
    force: bool = False,
) -> None:
    """
    Fetch new photos from Immich and index them.

    Skips photos already in the index unless force=True.
    """
    # Load existing index if any
    try:
        store = EmbeddingStore.load(store_path)
        indexed_ids = set(store.paths)
        print(f"[*] Existing index: {len(indexed_ids)} photos")
    except FileNotFoundError:
        store = EmbeddingStore()
        indexed_ids = set()
        print("[*] No existing index, starting fresh")

    # Load ONNX model once
    session = load_model(str(model_path))
    proj_weights = load_projection_weights(str(projection_path))
    print("[*] Vision model loaded")

    # Get all assets from Immich
    page = 1
    all_assets = []
    while True:
        assets = client.list_assets(page=page, page_size=200)
        if not assets:
            break
        all_assets.extend(assets)
        page += 1
        if len(assets) < 200:
            break

    # Filter to only IMAGE type
    photos = [a for a in all_assets if a.get("type") == "IMAGE"]
    print(
        f"[*] Found {len(photos)} photos in Immich "
        f"({len(all_assets) - len(photos)} videos skipped)"
    )

    # Filter to new ones
    to_index = [p for p in photos if p["id"] not in indexed_ids]
    if not force:
        skipped = len(photos) - len(to_index)
        if skipped:
            print(f"[*] {skipped} already indexed, skipped")
    else:
        to_index = photos
        store = EmbeddingStore()
        indexed_ids = set()

    if not to_index:
        print("[*] No new photos to index.")
        return

    # Download and index each new photo
    print(f"[*] Indexing {len(to_index)} photos from Immich ...")
    t_start = time.time()

    for i, asset in enumerate(to_index):
        asset_id = asset["id"]
        filename = asset.get("originalFileName", f"{asset_id}.jpg")

        try:
            t0 = time.time()

            # Download thumbnail (faster than full original for indexing)
            image_bytes = client.download_thumbnail(asset_id, size="preview")

            # Save to temp file for preprocessing
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp.write(image_bytes)
                tmp_path = tmp.name

            # Run through vision encoder
            embedding = full_pipeline(session, proj_weights, tmp_path)

            # Clean up temp file
            os.unlink(tmp_path)

            # Store with Immich asset ID as key
            store.add(asset_id, embedding)

            elapsed = time.time() - t0
            if (i + 1) % 10 == 0 or i == 0:
                print(
                    f"    [{i + 1}/{len(to_index)}] {filename}  "
                    f"({elapsed * 1000:.0f} ms)"
                )

        except Exception as e:  # noqa: BLE001  skip corrupt images
            print(f"    [!] Skipping {filename}: {e}")

    # Save index
    t_elapsed = time.time() - t_start
    store.save(store_path)
    print(
        f"[*] Indexed {len(to_index)} photos in {t_elapsed:.1f}s "
        f"({t_elapsed / len(to_index) * 1000:.0f} ms/photo avg)"
    )


def watch(
    client: ImmichClient,
    store_path: str,
    model_path: str,
    projection_path: str,
    interval: int,
    one_shot: bool = False,
) -> None:
    """
    Poll Immich for new photos and index them.

    Runs once if one_shot=True, otherwise loops forever.
    """
    print(f"[*] Watcher started. Polling every {interval}s")
    print("    Ctrl+C to stop\n")

    while True:
        try:
            index_new_photos(client, store_path, model_path, projection_path)
        except KeyboardInterrupt:
            print("\n[*] Watcher stopped.")
            return
        except Exception as e:  # noqa: BLE001  keep watcher alive
            print(f"[!] Error: {e}")

        if one_shot:
            break

        time.sleep(interval)


# ── CLI entry point ─────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Watch Immich for new photos and auto-index them"
    )
    parser.add_argument("--url", type=str, help="Immich server URL")
    parser.add_argument("--api-key", type=str, help="Immich API key")
    parser.add_argument("--email", type=str, help="Immich login email")
    parser.add_argument("--password", type=str, help="Immich password")
    parser.add_argument(
        "--interval",
        type=int,
        default=_DEFAULT_INTERVAL,
        help="Poll interval in seconds",
    )
    parser.add_argument(
        "--output", type=str, default=_DEFAULT_OUTPUT, help="Index output path"
    )
    parser.add_argument("--one-shot", action="store_true", help="Index once and exit")
    parser.add_argument("--force", action="store_true", help="Re-index all photos")
    parser.add_argument("--model", type=str, default="models/clip_vision_int8.onnx")
    parser.add_argument(
        "--projection", type=str, default="models/visual_projection.npy"
    )
    args = parser.parse_args()

    # Build client config
    client = ImmichClient(
        server_url=args.url or "",
        api_key=args.api_key or "",
        email=args.email or "",
        password=args.password or "",
    )

    if args.one_shot:
        index_new_photos(client, args.output, args.model, args.projection, args.force)
    else:
        watch(
            client,
            args.output,
            args.model,
            args.projection,
            args.interval,
        )


if __name__ == "__main__":
    main()
