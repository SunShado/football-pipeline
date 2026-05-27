"""
tests/test_extract.py
──────────────────────
Unit tests for the API client.
Uses the `responses` library to mock HTTP calls — no real API key needed.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
import responses as resp_lib

from ingestion.extract import BASE_URL, FootballAPIClient
from ingestion.schemas import Match, Scorer, Standing, Team
from ingestion.settings import Settings


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def settings(tmp_path):
    return Settings(
        football_api_key="test_key_123",
        competition_code="PL",
        season=2024,
        duckdb_path=str(tmp_path / "test.duckdb"),
    )


@pytest.fixture()
def client(settings):
    return FootballAPIClient(settings)


# ── Standings ─────────────────────────────────────────────────────────────────


@resp_lib.activate
def test_get_standings_returns_list_of_standings(client):
    resp_lib.add(
        resp_lib.GET,
        f"{BASE_URL}/competitions/PL/standings",
        json={
            "standings": [
                {
                    "stage": "REGULAR_SEASON",
                    "type": "TOTAL",
                    "table": [
                        {
                            "position": 1,
                            "team": {"id": 57, "name": "Arsenal FC", "shortName": "Arsenal"},
                            "playedGames": 30,
                            "won": 22,
                            "draw": 5,
                            "lost": 3,
                            "points": 71,
                            "goalsFor": 75,
                            "goalsAgainst": 28,
                            "goalDifference": 47,
                            "form": "W,W,W,D,W",
                        }
                    ],
                }
            ]
        },
        status=200,
    )

    standings = client.get_standings()

    assert len(standings) == 1
    assert isinstance(standings[0], Standing)
    s = standings[0]
    assert s.position == 1
    assert s.team_name == "Arsenal FC"
    assert s.points == 71
    assert s.won == 22
    assert s.goal_difference == 47
    assert s.table_type == "TOTAL"


# ── Matches ───────────────────────────────────────────────────────────────────


@resp_lib.activate
def test_get_matches_parses_finished_match(client):
    resp_lib.add(
        resp_lib.GET,
        f"{BASE_URL}/competitions/PL/matches",
        json={
            "matches": [
                {
                    "id": 999001,
                    "utcDate": "2024-12-26T15:00:00Z",
                    "status": "FINISHED",
                    "matchday": 18,
                    "stage": "REGULAR_SEASON",
                    "homeTeam": {"id": 57, "name": "Arsenal FC"},
                    "awayTeam": {"id": 65, "name": "Manchester City FC"},
                    "score": {
                        "winner": "HOME_TEAM",
                        "duration": "REGULAR",
                        "fullTime": {"home": 2, "away": 1},
                        "halfTime": {"home": 1, "away": 0},
                    },
                    "referees": [{"name": "Michael Oliver"}],
                }
            ]
        },
        status=200,
    )

    matches = client.get_matches()

    assert len(matches) == 1
    m = matches[0]
    assert isinstance(m, Match)
    assert m.match_id == 999001
    assert m.home_score_full_time == 2
    assert m.away_score_full_time == 1
    assert m.winner == "HOME_TEAM"
    assert m.matchday == 18


@resp_lib.activate
def test_get_matches_handles_scheduled_match_without_scores(client):
    resp_lib.add(
        resp_lib.GET,
        f"{BASE_URL}/competitions/PL/matches",
        json={
            "matches": [
                {
                    "id": 999002,
                    "utcDate": "2025-05-10T14:00:00Z",
                    "status": "SCHEDULED",
                    "matchday": 36,
                    "stage": "REGULAR_SEASON",
                    "homeTeam": {"id": 57, "name": "Arsenal FC"},
                    "awayTeam": {"id": 76, "name": "Wolverhampton Wanderers FC"},
                    "score": {
                        "winner": None,
                        "duration": "REGULAR",
                        "fullTime": {"home": None, "away": None},
                        "halfTime": {"home": None, "away": None},
                    },
                    "referees": [],
                }
            ]
        },
        status=200,
    )

    matches = client.get_matches()
    m = matches[0]

    assert m.home_score_full_time is None
    assert m.away_score_full_time is None
    assert m.winner is None


# ── Top Scorers ───────────────────────────────────────────────────────────────


@resp_lib.activate
def test_get_top_scorers_returns_ranked_list(client):
    resp_lib.add(
        resp_lib.GET,
        f"{BASE_URL}/competitions/PL/scorers",
        json={
            "scorers": [
                {
                    "player": {
                        "id": 1234,
                        "name": "Erling Haaland",
                        "nationality": "Norway",
                        "position": "Centre-Forward",
                        "dateOfBirth": "2000-07-21",
                    },
                    "team": {"id": 65, "name": "Manchester City FC"},
                    "goals": 25,
                    "assists": 5,
                    "penalties": 4,
                    "playedMatches": 28,
                }
            ]
        },
        status=200,
    )

    scorers = client.get_top_scorers()

    assert len(scorers) == 1
    s = scorers[0]
    assert isinstance(s, Scorer)
    assert s.rank == 1
    assert s.player_name == "Erling Haaland"
    assert s.goals == 25
    assert s.penalties == 4


# ── Teams ─────────────────────────────────────────────────────────────────────


@resp_lib.activate
def test_get_teams_returns_team_list(client):
    resp_lib.add(
        resp_lib.GET,
        f"{BASE_URL}/competitions/PL/teams",
        json={
            "teams": [
                {
                    "id": 57,
                    "name": "Arsenal FC",
                    "shortName": "Arsenal",
                    "tla": "ARS",
                    "crest": "https://crests.football-data.org/57.png",
                    "address": "75 Drayton Park, London N5 1BU",
                    "website": "http://www.arsenal.com",
                    "founded": 1886,
                    "clubColors": "Red / White",
                    "venue": "Emirates Stadium",
                }
            ]
        },
        status=200,
    )

    teams = client.get_teams()

    assert len(teams) == 1
    t = teams[0]
    assert isinstance(t, Team)
    assert t.team_id == 57
    assert t.tla == "ARS"
    assert t.founded == 1886


# ── Error handling ────────────────────────────────────────────────────────────


@resp_lib.activate
def test_api_raises_on_unauthorised(client):
    resp_lib.add(
        resp_lib.GET,
        f"{BASE_URL}/competitions/PL/standings",
        json={"message": "The resource you are looking for is restricted."},
        status=403,
    )

    with pytest.raises(Exception):
        client.get_standings()
