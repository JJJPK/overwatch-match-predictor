"""Overwatch 2 (5v5) live meta integration via OverFast REST API.

Because Blizzard does not expose individual 5v5 match-outcome histories, this
module provides a statistically transparent live matchup estimator using
real-time hero winrates, pickrates, and banrates sliced by region, platform,
competitive tier, and map — regularized with Empirical Bayes shrinkage toward
a 50% prior to suppress small-sample variance (e.g. 1% pickrate, 100% WR).
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import httpx

from src.config import METADATA_DIR

logger = logging.getLogger(__name__)

OVERFAST_BASE_URL = "https://overfast-api.tekrop.fr"
OW2_SNAPSHOT_PATH = METADATA_DIR / "ow2_snapshot.json"

PLATFORMS: tuple[str, ...] = ("pc", "console")
GAMEMODES: tuple[str, ...] = ("competitive", "quickplay")
REGIONS: tuple[str, ...] = ("asia", "americas", "europe")
DIVISIONS: tuple[str, ...] = (
    "all",
    "bronze",
    "silver",
    "gold",
    "platinum",
    "emerald",
    "diamond",
    "master",
    "grandmaster",
)


def _logit(p: float) -> float:
    p_clip = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p_clip / (1.0 - p_clip))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def empirical_bayes_winrate(
    raw_winrate_pct: float,
    pickrate_pct: float,
    prior_strength: float = 10.0,
    prior_winrate: float = 0.5,
) -> float:
    """Shrink noisy low-pickrate hero winrates toward a 50% prior.

    Args:
        raw_winrate_pct: Raw winrate percentage from OverFast API (0–100).
        pickrate_pct: Pickrate percentage proxy for effective sample size.
        prior_strength: Equivalent pickrate weight assigned to the prior.
        prior_winrate: Neutral winrate prior (0.5).
    """
    p_raw = min(max(raw_winrate_pct / 100.0, 0.0), 1.0)
    n_eff = max(pickrate_pct, 0.0)
    return (n_eff * p_raw + prior_strength * prior_winrate) / (n_eff + prior_strength)


class OW2LiveService:
    """Fetches and caches live OW2 5v5 hero/map metadata and stats from OverFast API."""

    def __init__(
        self,
        snapshot_path: Path = OW2_SNAPSHOT_PATH,
        cache_ttl_seconds: int = 900,
    ) -> None:
        self.snapshot_path = snapshot_path
        self.cache_ttl_seconds = cache_ttl_seconds
        self._snapshot = self._load_snapshot()
        self._stats_cache: dict[str, tuple[float, list[dict[str, Any]], str]] = {}

        self.heroes_list: list[dict[str, Any]] = self._snapshot.get("heroes", [])
        self.heroes_by_key: dict[str, dict[str, Any]] = {
            h["key"]: h for h in self.heroes_list if isinstance(h, dict) and "key" in h
        }
        self.maps_list: list[dict[str, Any]] = self._snapshot.get("maps", [])
        self.maps_by_key: dict[str, dict[str, Any]] = {
            m["key"]: m for m in self.maps_list if isinstance(m, dict) and "key" in m
        }

    def _load_snapshot(self) -> dict[str, Any]:
        if self.snapshot_path.exists():
            return json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        return {"heroes": [], "maps": [], "stats": {}}

    def get_hero_stats(
        self,
        platform: str = "pc",
        gamemode: str = "competitive",
        region: str = "asia",
        competitive_division: str = "all",
        map_key: str = "all",
        use_live: bool = True,
    ) -> tuple[dict[str, dict[str, Any]], str]:
        """Return hero stats keyed by hero key plus a source label (`live` / `snapshot`)."""
        cache_key = f"{platform}|{gamemode}|{region}|{competitive_division}|{map_key}"
        now = time.time()

        if cache_key in self._stats_cache:
            ts, rows, source = self._stats_cache[cache_key]
            if now - ts < self.cache_ttl_seconds:
                return {r["hero"]: r for r in rows}, source

        rows: list[dict[str, Any]] | None = None
        source = "snapshot"

        if use_live:
            params: dict[str, str] = {
                "platform": platform,
                "gamemode": gamemode,
                "region": region,
            }
            if gamemode == "competitive" and competitive_division != "all":
                params["competitive_division"] = competitive_division
            if map_key != "all":
                params["map"] = map_key
            try:
                resp = httpx.get(
                    f"{OVERFAST_BASE_URL}/heroes/stats",
                    params=params,
                    timeout=10.0,
                )
                resp.raise_for_status()
                payload = resp.json()
                if isinstance(payload, list) and len(payload) > 0:
                    rows = payload
                    source = "live_overfast_api"
            except Exception as exc:  # pragma: no cover - network fallback
                logger.warning("OverFast live stats request failed (%s); falling back to snapshot", exc)

        if rows is None:
            snap_stats = self._snapshot.get("stats", {})
            rows = (
                snap_stats.get(cache_key)
                or snap_stats.get(f"pc|competitive|{region}|all|all")
                or snap_stats.get("pc|competitive|americas|all|all")
                or []
            )
            source = "cached_snapshot"

        self._stats_cache[cache_key] = (now, rows, source)
        return {r["hero"]: r for r in rows}, source

    def predict_5v5(
        self,
        blue_heroes: list[str],
        red_heroes: list[str],
        platform: str = "pc",
        gamemode: str = "competitive",
        region: str = "asia",
        competitive_division: str = "all",
        map_key: str = "all",
        prior_strength: float = 10.0,
        use_live: bool = True,
    ) -> dict[str, Any]:
        """Estimate OW2 5v5 win probability using Empirical Bayes log-odds aggregation."""
        stats_by_hero, data_source = self.get_hero_stats(
            platform=platform,
            gamemode=gamemode,
            region=region,
            competitive_division=competitive_division,
            map_key=map_key,
            use_live=use_live,
        )

        def _summarize_team(team: list[str]) -> tuple[float, list[dict[str, Any]]]:
            total_logit = 0.0
            details: list[dict[str, Any]] = []
            for h in team:
                meta = self.heroes_by_key.get(h, {"name": h.title(), "role": "unknown"})
                st = stats_by_hero.get(h, {"pickrate": 0.0, "winrate": 50.0, "banrate": 0.0})
                raw_wr = float(st.get("winrate") or 50.0)
                pick = float(st.get("pickrate") or 0.0)
                ban = float(st.get("banrate") or 0.0)
                adj_wr = empirical_bayes_winrate(raw_wr, pick, prior_strength=prior_strength)
                lg = _logit(adj_wr)
                total_logit += lg
                details.append(
                    {
                        "key": h,
                        "name": meta.get("name", h.title()),
                        "role": meta.get("role", "unknown"),
                        "portrait": meta.get("portrait"),
                        "raw_winrate_pct": round(raw_wr, 2),
                        "adjusted_winrate_pct": round(adj_wr * 100.0, 2),
                        "pickrate_pct": round(pick, 2),
                        "banrate_pct": round(ban, 2),
                        "log_odds": round(lg, 4),
                    }
                )
            return total_logit, details

        blue_logit, blue_details = _summarize_team(blue_heroes)
        red_logit, red_details = _summarize_team(red_heroes)
        diff_logit = blue_logit - red_logit
        blue_prob = _sigmoid(diff_logit)

        # Recommend top swap upgrades for Blue (same role, not already picked)
        recommendations: list[dict[str, Any]] = []
        blue_set = set(blue_heroes)
        for current_hero in blue_details:
            role = current_hero["role"]
            best_alt: dict[str, Any] | None = None
            best_delta = 0.0
            for cand_key, cand_meta in self.heroes_by_key.items():
                if cand_key in blue_set or cand_meta.get("role") != role:
                    continue
                cand_st = stats_by_hero.get(cand_key)
                if not cand_st:
                    continue
                cand_pick = float(cand_st.get("pickrate") or 0.0)
                if cand_pick < 1.0:
                    continue
                cand_wr = empirical_bayes_winrate(
                    float(cand_st.get("winrate") or 50.0),
                    cand_pick,
                    prior_strength=prior_strength,
                )
                cand_logit = _logit(cand_wr)
                delta_logit = cand_logit - current_hero["log_odds"]
                if delta_logit > best_delta:
                    best_delta = delta_logit
                    new_prob = _sigmoid(diff_logit + delta_logit)
                    best_alt = {
                        "replace_hero": current_hero["key"],
                        "replace_name": current_hero["name"],
                        "role": role,
                        "suggest_hero": cand_key,
                        "suggest_name": cand_meta.get("name", cand_key.title()),
                        "winrate_lift_pp": round((new_prob - blue_prob) * 100.0, 2),
                        "suggested_adj_winrate_pct": round(cand_wr * 100.0, 2),
                        "suggested_pickrate_pct": round(cand_pick, 2),
                    }
            if best_alt is not None and best_alt["winrate_lift_pp"] > 0.1:
                recommendations.append(best_alt)
        recommendations.sort(key=lambda r: r["winrate_lift_pp"], reverse=True)

        return {
            "estimator_type": "live_meta_log_odds_empirical_bayes",
            "format": "5v5",
            "data_source": data_source,
            "context": {
                "platform": platform,
                "gamemode": gamemode,
                "region": region,
                "competitive_division": competitive_division,
                "map": map_key,
                "prior_strength": prior_strength,
            },
            "blue_win_probability": round(blue_prob, 4),
            "red_win_probability": round(1.0 - blue_prob, 4),
            "predicted_winner": "blue" if blue_prob >= 0.5 else "red",
            "blue_roster": blue_details,
            "red_roster": red_details,
            "swap_recommendations_for_blue": recommendations[:3],
            "note": (
                "Derived from live OverFast API aggregate hero winrates with Empirical Bayes "
                "shrinkage toward a 50% prior (Blizzard does not provide individual 5v5 match histories)."
            ),
        }
