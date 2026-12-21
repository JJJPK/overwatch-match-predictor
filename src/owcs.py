"""OWCS (Overwatch Champions Series) pro match ingestion & Elo predictor via Liquipedia API.

Parses structured {{Match}} / {{Map}} wikitext templates from Liquipedia Overwatch Wiki
(respecting gzip encoding and a descriptive User-Agent header) to extract:
  - Series matchups, dates, tournament names, team scores, winners
  - Per-map results & pro hero bans (t1b1 / t2b1)
  - Chronological Elo team ratings & head-to-head match win probability
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from src.config import METADATA_DIR

logger = logging.getLogger(__name__)

LIQUIPEDIA_API_URL = "https://liquipedia.net/overwatch/api.php"
LIQUIPEDIA_USER_AGENT = (
    "OverwatchMatchPredictor/1.0 (https://github.com/JJJPK/overwatch-match-predictor)"
)
OWCS_SNAPSHOT_PATH = METADATA_DIR / "owcs_snapshot.json"

DEFAULT_OWCS_PAGES: tuple[tuple[str, str], ...] = (
    ("Overwatch_Champions_Series/2026/World_Finals", "OWCS 2026 World Finals"),
    ("Overwatch_Champions_Series/2026/Midseason_Championship", "OWCS 2026 Midseason Championship"),
    ("Overwatch_Champions_Series/2026/Champions_Clash", "OWCS 2026 Champions Clash"),
    ("Overwatch_Champions_Series/2026/EMEA/Stage_3", "OWCS 2026 EMEA Stage 3"),
    ("Overwatch_Champions_Series/2026/NA/Stage_3", "OWCS 2026 NA Stage 3"),
    ("Overwatch_Champions_Series/2026/Asia/Stage_3/Korea", "OWCS 2026 Korea Stage 3"),
)

_TEAM_OPP_RE = re.compile(r"\{\{TeamOpponent\|([^|}\n]+)")
_DATE_RE = re.compile(r"\|date\s*=\s*(\d{4}-\d{2}-\d{2})")
_MAP_NAME_RE = re.compile(r"\|map\s*=\s*([^|\n}]+)")
_WINNER_RE = re.compile(r"\|winner\s*=\s*([12])")
_BAN_RE = re.compile(r"\|t[12]b\d+\s*=\s*([^|\n}]+)")


def _split_top_level_blocks(text: str, marker: str) -> list[str]:
    """Extract balanced {{marker ... }} template blocks from MediaWiki wikitext."""
    blocks: list[str] = []
    start = 0
    needle = "{{" + marker
    while True:
        idx = text.find(needle, start)
        if idx == -1:
            break
        depth = 0
        pos = idx
        while pos < len(text) - 1:
            pair = text[pos : pos + 2]
            if pair == "{{":
                depth += 1
                pos += 2
            elif pair == "}}":
                depth -= 1
                pos += 2
                if depth == 0:
                    blocks.append(text[idx:pos])
                    start = pos
                    break
            else:
                pos += 1
        else:
            break
    return blocks


def parse_owcs_wikitext(wikitext: str, tournament: str) -> list[dict[str, Any]]:
    """Parse OWCS match series, map outcomes, and hero bans from wikitext."""
    parsed_matches: list[dict[str, Any]] = []
    for block in _split_top_level_blocks(wikitext, "Match"):
        opps = _TEAM_OPP_RE.findall(block)
        if len(opps) < 2:
            continue
        team1 = opps[0].strip()
        team2 = opps[1].strip()
        if not team1 or not team2 or team1.upper() == "TBD" or team2.upper() == "TBD":
            continue

        date_m = _DATE_RE.search(block)
        match_date = date_m.group(1) if date_m else "unknown"

        maps: list[dict[str, Any]] = []
        t1_wins = 0
        t2_wins = 0
        bans: list[str] = []

        for mblock in _split_top_level_blocks(block, "Map"):
            m_name = _MAP_NAME_RE.search(mblock)
            w_m = _WINNER_RE.search(mblock)
            map_name = m_name.group(1).strip() if m_name else "unknown"
            winner_side = int(w_m.group(1)) if w_m else None
            map_bans = [b.strip().lower() for b in _BAN_RE.findall(mblock) if b.strip()]
            bans.extend(map_bans)
            if winner_side == 1:
                t1_wins += 1
            elif winner_side == 2:
                t2_wins += 1
            if winner_side in (1, 2):
                maps.append(
                    {
                        "map": map_name,
                        "winner": team1 if winner_side == 1 else team2,
                        "bans": map_bans,
                    }
                )

        if t1_wins == 0 and t2_wins == 0:
            continue
        series_winner = team1 if t1_wins > t2_wins else (team2 if t2_wins > t1_wins else "draw")
        if series_winner == "draw":
            continue

        parsed_matches.append(
            {
                "tournament": tournament,
                "date": match_date,
                "team1": team1,
                "team2": team2,
                "score1": t1_wins,
                "score2": t2_wins,
                "winner": series_winner,
                "bans": bans,
                "maps": maps,
            }
        )
    return parsed_matches


def fetch_owcs_tournament(page: str, label: str, timeout: float = 20.0) -> list[dict[str, Any]]:
    """Fetch and parse one OWCS tournament page from Liquipedia API."""
    headers = {
        "User-Agent": LIQUIPEDIA_USER_AGENT,
        "Accept-Encoding": "gzip",
    }
    params = {
        "action": "parse",
        "page": page,
        "prop": "wikitext",
        "format": "json",
    }
    resp = httpx.get(LIQUIPEDIA_API_URL, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    wt = payload.get("parse", {}).get("wikitext", {}).get("*", "")
    if not wt:
        logger.warning("No wikitext returned for %s", page)
        return []
    return parse_owcs_wikitext(wt, label)


def sync_owcs_snapshot(
    pages: tuple[tuple[str, str], ...] = DEFAULT_OWCS_PAGES,
    dest_path: Path = OWCS_SNAPSHOT_PATH,
    delay_seconds: float = 2.0,
) -> dict[str, Any]:
    """Fetch multiple OWCS 2026 tournaments and save a local JSON snapshot."""
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    all_matches: list[dict[str, Any]] = []
    tournaments_fetched: list[dict[str, Any]] = []

    for i, (page, label) in enumerate(pages):
        if i > 0:
            time.sleep(delay_seconds)
        try:
            ms = fetch_owcs_tournament(page, label)
            logger.info("Parsed %d matches from %s", len(ms), label)
            all_matches.extend(ms)
            tournaments_fetched.append({"page": page, "label": label, "matches": len(ms)})
        except Exception as exc:  # pragma: no cover - network resilience
            logger.warning("Failed to fetch %s: %s", label, exc)

    # Sort chronologically for leak-free Elo updates
    all_matches.sort(key=lambda m: m.get("date", "0000-00-00"))
    snapshot = {
        "source": "Liquipedia Overwatch Wiki API",
        "tournaments": tournaments_fetched,
        "matches": all_matches,
    }
    dest_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    return snapshot


def _canonicalize_teams(matches: list[dict[str, Any]]) -> dict[str, str]:
    """Map case-variants of team names (e.g. 'ZETA Division' vs 'ZETA DIVISION') to one canonical form."""
    by_lower: dict[str, Counter[str]] = {}
    for m in matches:
        for key in ("team1", "team2", "winner"):
            name = m.get(key)
            if not name:
                continue
            by_lower.setdefault(name.lower(), Counter())[name] += 1
    return {low: counts.most_common(1)[0][0] for low, counts in by_lower.items()}


def compute_elo_ratings(
    matches: list[dict[str, Any]],
    base_elo: float = 1500.0,
    k_factor: float = 32.0,
) -> tuple[dict[str, float], dict[str, dict[str, int]]]:
    """Compute chronological Elo ratings and W/L records from OWCS series results."""
    canon = _canonicalize_teams(matches)
    sorted_matches = sorted(matches, key=lambda m: m.get("date", "0000-00-00"))
    ratings: dict[str, float] = {}
    records: dict[str, dict[str, int]] = {}

    for m in sorted_matches:
        t1 = canon.get(m["team1"].lower(), m["team1"])
        t2 = canon.get(m["team2"].lower(), m["team2"])
        winner = canon.get(m["winner"].lower(), m["winner"])
        r1 = ratings.get(t1, base_elo)
        r2 = ratings.get(t2, base_elo)
        records.setdefault(t1, {"wins": 0, "losses": 0, "maps_won": 0, "maps_lost": 0})
        records.setdefault(t2, {"wins": 0, "losses": 0, "maps_won": 0, "maps_lost": 0})

        exp1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
        act1 = 1.0 if winner == t1 else 0.0
        # Slight margin-of-victory multiplier (bounded)
        s1, s2 = int(m.get("score1", 1)), int(m.get("score2", 0))
        mov = 1.0 + 0.15 * max(abs(s1 - s2) - 1, 0)

        delta = k_factor * mov * (act1 - exp1)
        ratings[t1] = r1 + delta
        ratings[t2] = r2 - delta

        if act1 == 1.0:
            records[t1]["wins"] += 1
            records[t2]["losses"] += 1
        else:
            records[t2]["wins"] += 1
            records[t1]["losses"] += 1
        records[t1]["maps_won"] += s1
        records[t1]["maps_lost"] += s2
        records[t2]["maps_won"] += s2
        records[t2]["maps_lost"] += s1

    return ratings, records


class OWCSService:
    """Serves OWCS 2026 pro team Elo ratings, hero ban stats, and matchup predictions."""

    def __init__(self, snapshot_path: Path = OWCS_SNAPSHOT_PATH) -> None:
        self.snapshot_path = snapshot_path
        self.snapshot = self._load_snapshot()
        self.matches: list[dict[str, Any]] = self.snapshot.get("matches", [])
        self.tournaments: list[dict[str, Any]] = self.snapshot.get("tournaments", [])
        self.ratings, self.records = compute_elo_ratings(self.matches)
        self.ban_counts: Counter[str] = Counter()
        for m in self.matches:
            for b in m.get("bans", []):
                if b:
                    self.ban_counts[b] += 1

    def _load_snapshot(self) -> dict[str, Any]:
        if self.snapshot_path.exists():
            return json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        return {"source": "unavailable", "tournaments": [], "matches": []}

    @property
    def teams(self) -> list[str]:
        return sorted(self.ratings.keys(), key=lambda t: self.ratings[t], reverse=True)

    def leaderboard(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for rank, team in enumerate(self.teams, start=1):
            rec = self.records[team]
            total = rec["wins"] + rec["losses"]
            rows.append(
                {
                    "rank": rank,
                    "team": team,
                    "elo": round(self.ratings[team], 1),
                    "wins": rec["wins"],
                    "losses": rec["losses"],
                    "win_rate_pct": round((rec["wins"] / total) * 100.0, 1) if total else 0.0,
                    "map_diff": rec["maps_won"] - rec["maps_lost"],
                }
            )
        return rows

    def top_bans(self, limit: int = 15) -> list[dict[str, Any]]:
        total_maps = sum(len(m.get("maps", [])) for m in self.matches) or 1
        return [
            {
                "hero": hero.title(),
                "hero_key": hero,
                "bans": count,
                "ban_rate_pct": round((count / total_maps) * 100.0, 1),
            }
            for hero, count in self.ban_counts.most_common(limit)
        ]

    def predict_match(self, team1: str, team2: str) -> dict[str, Any]:
        canon = _canonicalize_teams(self.matches)
        t1 = canon.get(team1.lower(), team1)
        t2 = canon.get(team2.lower(), team2)
        r1 = self.ratings.get(t1, 1500.0)
        r2 = self.ratings.get(t2, 1500.0)
        p1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))

        pair = {t1.lower(), t2.lower()}
        h2h = [
            m
            for m in self.matches
            if {m["team1"].lower(), m["team2"].lower()} == pair
        ]
        t1_h2h_wins = sum(1 for m in h2h if m["winner"].lower() == t1.lower())
        t2_h2h_wins = sum(1 for m in h2h if m["winner"].lower() == t2.lower())

        return {
            "team1": t1,
            "team2": t2,
            "team1_elo": round(r1, 1),
            "team2_elo": round(r2, 1),
            "elo_diff": round(r1 - r2, 1),
            "team1_win_probability": round(p1, 4),
            "team2_win_probability": round(1.0 - p1, 4),
            "predicted_winner": t1 if p1 >= 0.5 else t2,
            "head_to_head": {
                "matches_played": len(h2h),
                "team1_wins": t1_h2h_wins,
                "team2_wins": t2_h2h_wins,
            },
            "data_source": self.snapshot.get("source", "Liquipedia Overwatch Wiki API"),
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    snap = sync_owcs_snapshot()
    svc = OWCSService()
    print(f"Synced {len(snap['matches'])} OWCS matches across {len(snap['tournaments'])} tournaments")
    print("Top 5 Elo:", svc.leaderboard()[:5])
    print("Top 5 Bans:", svc.top_bans(5))
