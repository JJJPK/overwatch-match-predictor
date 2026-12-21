"""Data ingestion helpers: Zenodo match dataset download and OverFast API metadata client."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx

from src.config import (
    DATASET_TO_OVERFAST_KEY,
    HERO_LIST,
    HERO_METADATA_PATH,
    METADATA_DIR,
    OVERFAST_HEROES_URL,
    OW1_HERO_ROLES,
    RAW_DATA_PATH,
    ZENODO_DATASET_URL,
)

logger = logging.getLogger(__name__)


def download_match_dataset(
    dest_path: Path = RAW_DATA_PATH,
    url: str = ZENODO_DATASET_URL,
    force: bool = False,
) -> Path:
    """Stream-download the Zenodo OverTrack match dataset if not already cached locally."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and not force:
        logger.info("Using cached dataset at %s", dest_path)
        return dest_path

    logger.info("Downloading Overwatch match dataset from %s ...", url)
    with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
        resp.raise_for_status()
        with dest_path.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
    logger.info("Saved dataset to %s (%d bytes)", dest_path, dest_path.stat().st_size)
    return dest_path


def fetch_overfast_hero_metadata(
    dest_path: Path = HERO_METADATA_PATH,
    url: str = OVERFAST_HEROES_URL,
    timeout: float = 15.0,
) -> dict[str, dict[str, Any]]:
    """Fetch live hero metadata (display names, portraits, OW2 roles) from OverFast REST API.

    Falls back gracefully to local OW1 metadata if the remote API is unreachable.
    """
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    by_overfast_key: dict[str, dict[str, Any]] = {}

    try:
        resp = httpx.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        for item in payload:
            if isinstance(item, dict) and "key" in item:
                by_overfast_key[item["key"]] = item
        logger.info("Fetched %d heroes from OverFast API", len(by_overfast_key))
    except Exception as exc:  # pragma: no cover - network fallback
        logger.warning("OverFast API unavailable (%s); using local fallback metadata", exc)

    metadata: dict[str, dict[str, Any]] = {}
    for hero_key in HERO_LIST:
        api_key = DATASET_TO_OVERFAST_KEY.get(hero_key, hero_key)
        api_entry = by_overfast_key.get(api_key, {})
        metadata[hero_key] = {
            "key": hero_key,
            "overfast_key": api_key,
            "name": api_entry.get("name", hero_key.replace("_", " ").title()),
            "ow1_role": OW1_HERO_ROLES[hero_key],
            "ow2_role": api_entry.get("role", OW1_HERO_ROLES[hero_key]),
            "portrait": api_entry.get("portrait"),
        }

    dest_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_hero_metadata(path: Path = HERO_METADATA_PATH) -> dict[str, dict[str, Any]]:
    """Load cached hero metadata JSON, generating fallback metadata if missing."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        h: {
            "key": h,
            "overfast_key": DATASET_TO_OVERFAST_KEY.get(h, h),
            "name": DATASET_TO_OVERFAST_KEY.get(h, h).replace("-", " ").title(),
            "ow1_role": OW1_HERO_ROLES[h],
            "ow2_role": OW1_HERO_ROLES[h],
            "portrait": None,
        }
        for h in HERO_LIST
    }


def load_raw_matches(path: Path = RAW_DATA_PATH) -> list[dict[str, Any]]:
    """Load usable binary-outcome matches (WIN/LOSS) with non-empty compositions."""
    matches: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record.get("result") not in ("WIN", "LOSS"):
                continue
            comps = record.get("compositions")
            if not comps or not comps.get("blue") or not comps.get("red"):
                continue
            matches.append(record)
    return matches


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download_match_dataset()
    meta = fetch_overfast_hero_metadata()
    print(f"Cached metadata for {len(meta)} heroes at {HERO_METADATA_PATH}")
