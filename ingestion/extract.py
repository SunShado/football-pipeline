"""
ingestion/extract.py
────────────────────
Football Data API client.

Wraps the football-data.org REST API with:
  - Automatic retry on transient failures
  - Rate-limit awareness (10 req/min on free tier)
  - Pydantic response models for type safety
  - Structured logging
"""

from __future__ import annotations

import time
from datetime import date, datetime
from typing import Any

import requests
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ingestion.schemas import Competition, Match, Scorer, Standing, Team
from ingestion.settings import Settings

# ── Constants ────────────────────────────────────────────────────────────────

BASE_URL = "https://api.football-data.org/v4"
FREE_TIER_RATE_LIMIT_SECONDS = 6  # 10 requests per minute → 1 req / 6s


# ── Client ───────────────────────────────────────────────────────────────────


class FootballAPIClient:
    """Thin, type-safe wrapper around the football-data.org v4 API."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self._session = requests.Session()
        self._session.headers.update(
            {"X-Auth-Token": self.settings.football_api_key}
        )
        self._last_request_time: float = 0.0

    # ── Private helpers ───────────────────────────────────────────────────────

    def _throttle(self) -> None:
        """Respect free-tier rate limit (10 req/min)."""
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < FREE_TIER_RATE_LIMIT_SECONDS:
            sleep_for = FREE_TIER_RATE_LIMIT_SECONDS - elapsed
            logger.debug(f"Rate-limiting: sleeping {sleep_for:.2f}s")
            time.sleep(sleep_for)

    @retry(
        retry=retry_if_exception_type(requests.HTTPError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=30),
        reraise=True,
    )
    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict:
        """Make a GET request with retry logic."""
        self._throttle()
        url = f"{BASE_URL}{path}"
        logger.info(f"GET {url} | params={params}")

        response = self._session.get(url, params=params, timeout=30)
        self._last_request_time = time.monotonic()

        if response.status_code == 429:
            retry_after = int(response.headers.get("X-RequestCounter-Reset", 60))
            logger.warning(f"Rate limited. Retrying after {retry_after}s")
            time.sleep(retry_after)
            response.raise_for_status()

        response.raise_for_status()
        return response.json()

    # ── Public API methods ────────────────────────────────────────────────────

    def get_competition(self, code: str | None = None) -> Competition:
        """Fetch competition metadata."""
        code = code or self.settings.competition_code
        data = self._get(f"/competitions/{code}")
        return Competition(**data)

    def get_standings(
        self,
        code: str | None = None,
        season: int | None = None,
    ) -> list[Standing]:
        """Fetch current league standings (all three types: TOTAL, HOME, AWAY)."""
        code = code or self.settings.competition_code
        params = {"season": season or self.settings.season}
        data = self._get(f"/competitions/{code}/standings", params=params)

        standings: list[Standing] = []
        for table_type in data.get("standings", []):
            for row in table_type.get("table", []):
                standings.append(
                    Standing(
                        season=season or self.settings.season,
                        stage=table_type.get("stage"),
                        table_type=table_type.get("type"),  # TOTAL / HOME / AWAY
                        position=row["position"],
                        team_id=row["team"]["id"],
                        team_name=row["team"]["name"],
                        team_short_name=row["team"].get("shortName"),
                        played_games=row["playedGames"],
                        won=row["won"],
                        draw=row["draw"],
                        lost=row["lost"],
                        points=row["points"],
                        goals_for=row["goalsFor"],
                        goals_against=row["goalsAgainst"],
                        goal_difference=row["goalDifference"],
                        form=row.get("form"),
                    )
                )
        return standings

    def get_matches(
        self,
        code: str | None = None,
        season: int | None = None,
        matchday: int | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> list[Match]:
        """Fetch matches, optionally filtered by matchday or date range."""
        code = code or self.settings.competition_code
        params: dict[str, Any] = {"season": season or self.settings.season}
        if matchday:
            params["matchday"] = matchday
        if date_from:
            params["dateFrom"] = date_from.isoformat()
        if date_to:
            params["dateTo"] = date_to.isoformat()

        data = self._get(f"/competitions/{code}/matches", params=params)

        matches: list[Match] = []
        for m in data.get("matches", []):
            matches.append(
                Match(
                    match_id=m["id"],
                    season=season or self.settings.season,
                    utc_date=datetime.fromisoformat(
                        m["utcDate"].replace("Z", "+00:00")
                    ),
                    status=m["status"],
                    matchday=m.get("matchday"),
                    stage=m.get("stage"),
                    home_team_id=m["homeTeam"]["id"],
                    home_team_name=m["homeTeam"]["name"],
                    away_team_id=m["awayTeam"]["id"],
                    away_team_name=m["awayTeam"]["name"],
                    home_score_full_time=m["score"]["fullTime"].get("home"),
                    away_score_full_time=m["score"]["fullTime"].get("away"),
                    home_score_half_time=m["score"]["halfTime"].get("home"),
                    away_score_half_time=m["score"]["halfTime"].get("away"),
                    winner=m["score"].get("winner"),
                    duration=m["score"].get("duration"),
                    referees=[r.get("name") for r in m.get("referees", [])],
                )
            )
        return matches

    def get_top_scorers(
        self,
        code: str | None = None,
        season: int | None = None,
        limit: int = 20,
    ) -> list[Scorer]:
        """Fetch top goal scorers for the competition."""
        code = code or self.settings.competition_code
        params = {"season": season or self.settings.season, "limit": limit}
        data = self._get(f"/competitions/{code}/scorers", params=params)

        scorers: list[Scorer] = []
        for idx, s in enumerate(data.get("scorers", []), start=1):
            p = s["player"]
            scorers.append(
                Scorer(
                    rank=idx,
                    player_id=p["id"],
                    player_name=p["name"],
                    nationality=p.get("nationality"),
                    position=p.get("position"),
                    date_of_birth=p.get("dateOfBirth"),
                    team_id=s["team"]["id"],
                    team_name=s["team"]["name"],
                    goals=s.get("goals", 0),
                    assists=s.get("assists", 0),
                    penalties=s.get("penalties") or 0,
                    played_matches=s.get("playedMatches", 0),
                    season=season or self.settings.season,
                )
            )
        return scorers

    def get_teams(
        self,
        code: str | None = None,
        season: int | None = None,
    ) -> list[Team]:
        """Fetch all teams in a competition."""
        code = code or self.settings.competition_code
        params = {"season": season or self.settings.season}
        data = self._get(f"/competitions/{code}/teams", params=params)

        teams: list[Team] = []
        for t in data.get("teams", []):
            teams.append(
                Team(
                    team_id=t["id"],
                    name=t["name"],
                    short_name=t.get("shortName"),
                    tla=t.get("tla"),
                    crest_url=t.get("crest"),
                    address=t.get("address"),
                    website=t.get("website"),
                    founded=t.get("founded"),
                    club_colors=t.get("clubColors"),
                    venue=t.get("venue"),
                )
            )
        return teams
