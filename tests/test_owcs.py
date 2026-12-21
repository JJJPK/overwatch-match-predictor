"""Unit and API tests for OWCS Liquipedia parser and Elo predictor."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app
from src.owcs import OWCSService, compute_elo_ratings, parse_owcs_wikitext

client = TestClient(app)


def test_parse_owcs_wikitext_extracts_matches_and_bans() -> None:
    sample = """
    {{Match
        |date=2026-12-02 - 15:05 {{Abbr/CST}}
        |opponent1={{TeamOpponent|Team Liquid}}
        |opponent2={{TeamOpponent|TSM}}
        |map1={{Map|map=Oasis|score1=2|score2=0|winner=1|t1b1=ana|t2b1=zarya}}
        |map2={{Map|map=Esperanca|score1=1|score2=0|winner=1|t1b1=kiriko|t2b1=bastion}}
    }}
    """
    parsed = parse_owcs_wikitext(sample, "Test Cup")
    assert len(parsed) == 1
    assert parsed[0]["winner"] == "Team Liquid"
    assert parsed[0]["score1"] == 2
    assert parsed[0]["score2"] == 0
    assert set(parsed[0]["bans"]) == {"ana", "zarya", "kiriko", "bastion"}


def test_elo_canonicalizes_team_case() -> None:
    matches = [
        {"date": "2026-10-01", "team1": "ZETA Division", "team2": "T1", "score1": 3, "score2": 1, "winner": "ZETA Division"},
        {"date": "2026-10-02", "team1": "ZETA DIVISION", "team2": "TSM", "score1": 3, "score2": 0, "winner": "ZETA DIVISION"},
    ]
    ratings, _ = compute_elo_ratings(matches)
    zeta_keys = [k for k in ratings if k.lower() == "zeta division"]
    assert len(zeta_keys) == 1


def test_owcs_service_loaded_and_symmetric() -> None:
    svc = OWCSService()
    assert len(svc.matches) > 0
    teams = svc.teams
    assert len(teams) >= 2
    p1 = svc.predict_match(teams[0], teams[1])
    p2 = svc.predict_match(teams[1], teams[0])
    assert abs((p1["team1_win_probability"] + p2["team1_win_probability"]) - 1.0) < 1e-3


def test_owcs_api_endpoints() -> None:
    meta = client.get("/owcs/meta")
    assert meta.status_code == 200
    body = meta.json()
    assert body["match_count"] > 0
    assert len(body["leaderboard"]) >= 2

    t1, t2 = body["teams"][0], body["teams"][1]
    pred = client.post("/owcs/predict", json={"team1": t1, "team2": t2})
    assert pred.status_code == 200
    assert 0.0 <= pred.json()["team1_win_probability"] <= 1.0
