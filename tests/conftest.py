"""
tests/conftest.py
──────────────────
Shared pytest fixtures.
"""

import pytest

from ingestion.settings import Settings


@pytest.fixture(scope="session")
def test_settings(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    return Settings(
        football_api_key="test_key",
        competition_code="PL",
        season=2024,
        duckdb_path=str(tmp / "test.duckdb"),
        raw_data_path=str(tmp / "raw"),
    )
