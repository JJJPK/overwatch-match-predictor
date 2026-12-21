"""Configuration, paths, hero roster mapping, and training constants."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "overwatch.jsonl"
METADATA_DIR = DATA_DIR / "metadata"
HERO_METADATA_PATH = METADATA_DIR / "heroes.json"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

ZENODO_DATASET_URL = (
    "https://zenodo.org/api/records/10359600/files/overwatch.jsonl/content"
)
OVERFAST_HEROES_URL = "https://overfast-api.tekrop.fr/heroes"

# Canonical 32 heroes present in the Zenodo OverTrack match dataset (OW1 6v6 era)
HERO_LIST: tuple[str, ...] = (
    "ana",
    "ashe",
    "baptiste",
    "bastion",
    "brigitte",
    "doomfist",
    "dva",
    "echo",
    "genji",
    "hammond",
    "hanzo",
    "junkrat",
    "lucio",
    "mccree",
    "mei",
    "mercy",
    "moira",
    "orisa",
    "pharah",
    "reaper",
    "reinhardt",
    "roadhog",
    "sigma",
    "soldier",
    "sombra",
    "symmetra",
    "torbjorn",
    "tracer",
    "widowmaker",
    "winston",
    "zarya",
    "zenyatta",
)

# Map legacy dataset hero keys to current OverFast API keys
DATASET_TO_OVERFAST_KEY: dict[str, str] = {
    "hammond": "wrecking-ball",
    "mccree": "cassidy",
    "soldier": "soldier-76",
}

# Fallback OW1 6v6 role mapping (used if OverFast API is unreachable or roles shifted in OW2)
# Note: Doomfist was Damage in the 2020 OW1 dataset (moved to Tank in OW2).
OW1_HERO_ROLES: dict[str, str] = {
    "dva": "tank",
    "hammond": "tank",
    "orisa": "tank",
    "reinhardt": "tank",
    "roadhog": "tank",
    "sigma": "tank",
    "winston": "tank",
    "zarya": "tank",
    "ashe": "damage",
    "bastion": "damage",
    "doomfist": "damage",
    "echo": "damage",
    "genji": "damage",
    "hanzo": "damage",
    "junkrat": "damage",
    "mccree": "damage",
    "mei": "damage",
    "pharah": "damage",
    "reaper": "damage",
    "soldier": "damage",
    "sombra": "damage",
    "symmetra": "damage",
    "torbjorn": "damage",
    "tracer": "damage",
    "widowmaker": "damage",
    "ana": "support",
    "baptiste": "support",
    "brigitte": "support",
    "lucio": "support",
    "mercy": "support",
    "moira": "support",
    "zenyatta": "support",
}

ROLES: tuple[str, ...] = ("tank", "damage", "support")

RANDOM_SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
