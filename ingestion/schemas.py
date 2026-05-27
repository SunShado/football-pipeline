"""
ingestion/schemas.py
─────────────────────
Pydantic models for football API responses.
These act as a contract between the API and our pipeline.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field


class Competition(BaseModel):
    id: int
    name: str
    code: str
    type: Optional[str] = None
    emblem: Optional[str] = None


class Standing(BaseModel):
    season: int
    stage: Optional[str] = None
    table_type: str  # TOTAL, HOME, AWAY
    position: int
    team_id: int
    team_name: str
    team_short_name: Optional[str] = None
    played_games: int
    won: int
    draw: int
    lost: int
    points: int
    goals_for: int
    goals_against: int
    goal_difference: int
    form: Optional[str] = None  # e.g. "W,W,D,L,W"


class Match(BaseModel):
    match_id: int
    season: int
    utc_date: datetime
    status: str  # SCHEDULED, LIVE, IN_PLAY, PAUSED, FINISHED, etc.
    matchday: Optional[int] = None
    stage: Optional[str] = None
    home_team_id: int
    home_team_name: str
    away_team_id: int
    away_team_name: str
    home_score_full_time: Optional[int] = None
    away_score_full_time: Optional[int] = None
    home_score_half_time: Optional[int] = None
    away_score_half_time: Optional[int] = None
    winner: Optional[str] = None  # HOME_TEAM, AWAY_TEAM, DRAW
    duration: Optional[str] = None  # REGULAR, EXTRA_TIME, PENALTY_SHOOTOUT
    referees: list[str] = Field(default_factory=list)


class Scorer(BaseModel):
    rank: int
    player_id: int
    player_name: str
    nationality: Optional[str] = None
    position: Optional[str] = None
    date_of_birth: Optional[str] = None
    team_id: int
    team_name: str
    goals: int = 0
    assists: int = 0
    penalties: Optional[int] = 0
    played_matches: int = 0
    season: int


class Team(BaseModel):
    team_id: int
    name: str
    short_name: Optional[str] = None
    tla: Optional[str] = None  # Three-letter abbreviation
    crest_url: Optional[str] = None
    address: Optional[str] = None
    website: Optional[str] = None
    founded: Optional[int] = None
    club_colors: Optional[str] = None
    venue: Optional[str] = None
