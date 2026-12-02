"""
immich.py
────────────────────────────────────────────
  Immich API client — list assets, download photos,
  authenticate with email/password or API key.

  Usage:
      from src.bridge.immich import ImmichClient

      client = ImmichClient(
          server_url="https://immich.mydomain.com",
          api_key="your-api-key",
      )

      for asset in client.list_assets():
          print(asset["id"], asset["originalFileName"])

      image_data = client.download_original(asset_id)
──────────────────────────────────────────────────────────────────
"""

import os

import requests


class ImmichClient:
    """
    Lightweight Immich API client.

    Supports authentication via:
    1. API key (Immich v1.96+) — set in Immich user settings
    2. Email/password login (falls back if no API key)
    """

    def __init__(
        self,
        server_url: str = "",
        api_key: str = "",
        email: str = "",
        password: str = "",
        timeout: int = 30,
    ):
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        self._token: str | None = None
        self._session = requests.Session()

        if api_key:
            self._session.headers.update({"x-api-key": api_key})
            print("[*] Immich: authenticating with API key")
        elif email and password:
            self._token = self._login(email, password)
            self._session.headers.update({"Authorization": f"Bearer {self._token}"})
        else:
            # Try env vars
            self._from_env()

        # Test connection
        self._ping()

    def _from_env(self) -> None:
        """Read config from environment variables as fallback."""
        url = os.environ.get("IMMICH_SERVER_URL", self.server_url)
        key = os.environ.get("IMMICH_API_KEY", "")
        email = os.environ.get("IMMICH_EMAIL", "")
        pw = os.environ.get("IMMICH_PASSWORD", "")

        if key:
            self.server_url = url
            self._session.headers.update({"x-api-key": key})
            return
        if email and pw and url:
            self.server_url = url
            self._token = self._login(email, pw)
            self._session.headers.update({"Authorization": f"Bearer {self._token}"})
            return

        raise ValueError(
            "Immich credentials not provided. Pass api_key, or "
            "email+password, or set IMMICH_SERVER_URL + IMMICH_API_KEY env vars."
        )

    def _login(self, email: str, password: str) -> str:
        """Authenticate with email/password and return access token."""
        resp = self._session.post(
            f"{self.server_url}/api/auth/login",
            json={"email": email, "password": password},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        token = resp.json().get("accessToken", "")
        print(f"[OK] Immich: logged in as {email}")
        return token

    def _ping(self) -> None:
        """Verify the server is reachable and API works."""
        try:
            resp = self._session.get(
                f"{self.server_url}/api/server-info",
                timeout=self.timeout,
            )
            resp.raise_for_status()
            info = resp.json()
            version = info.get("version", info.get("serverVersion", "?"))
            print(f"[OK] Immich server: {self.server_url}  (v{version})")
        except requests.RequestException as e:
            raise ConnectionError(
                f"Cannot reach Immich server at {self.server_url}: {e}"
            )

    def list_assets(
        self,
        page: int = 1,
        page_size: int = 100,
        album_id: str | None = None,
    ) -> list[dict]:
        """
        List assets (photos/videos) from Immich.

        Returns a list of asset dicts with keys:
            id, originalFileName, createdAt, type (IMAGE/VIDEO),
            fileSizeInByte, ...
        """
        params = {"size": page_size, "page": page}
        if album_id:
            params["albumId"] = album_id

        resp = self._session.get(
            f"{self.server_url}/api/assets",
            params=params,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()

        if isinstance(data, list):
            return data
        # Immich returns {"items": [...], "total": ...} or similar
        return data.get("items", data.get("assets", []))

    def get_asset(self, asset_id: str) -> dict:
        """Get details for a single asset."""
        resp = self._session.get(
            f"{self.server_url}/api/assets/{asset_id}",
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def download_original(self, asset_id: str) -> bytes:
        """Download the original (full-res) photo as bytes."""
        resp = self._session.get(
            f"{self.server_url}/api/assets/{asset_id}/original",
            timeout=self.timeout * 2,
        )
        resp.raise_for_status()
        return resp.content

    def download_thumbnail(self, asset_id: str, size: str = "thumbnail") -> bytes:
        """
        Download a smaller version of the photo.

        size options: thumbnail (small), original (full), preview (medium)
        """
        resp = self._session.get(
            f"{self.server_url}/api/assets/{asset_id}/{size}",
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.content

    def list_albums(self) -> list[dict]:
        """List all albums."""
        resp = self._session.get(
            f"{self.server_url}/api/albums",
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            return data
        return data.get("items", data.get("albums", []))


# ── Quick test ──────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.bridge.immich <server_url> [api_key]")
        print("   Or: set IMMICH_SERVER_URL and IMMICH_API_KEY env vars")
        sys.exit(1)

    url = sys.argv[1]
    key = sys.argv[2] if len(sys.argv) > 2 else ""

    client = ImmichClient(server_url=url, api_key=key)

    print("\n[*] Albums:")
    for album in client.list_albums()[:5]:
        print(f"    {album.get('id', '?')[:20]}  {album.get('albumName', '?')}")

    print("\n[*] Recent assets:")
    assets = client.list_assets(page=1, page_size=10)
    for a in assets:
        name = a.get("originalFileName", "?")
        type_ = a.get("type", "?")
        print(f"    {a['id'][:20]}  {name}  ({type_})")
    print(f"    ... ({len(assets)} on this page)")
