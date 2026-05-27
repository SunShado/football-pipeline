from ingestion.settings import Settings
from ingestion.extract import FootballAPIClient
from ingestion.load import (
    initialise_schema, load_matches,
    load_scorers, load_standings, load_teams
)

settings = Settings()
print(f"Starting pipeline: {settings.competition_code} {settings.season}")

print("Initialising schema...")
initialise_schema(settings)

client = FootballAPIClient(settings)

print("Extracting teams...")
load_teams(client.get_teams(), settings)

print("Extracting standings...")
load_standings(client.get_standings(), settings)

print("Extracting matches...")
load_matches(client.get_matches(), settings)

print("Extracting top scorers...")
load_scorers(client.get_top_scorers(), settings)

print("Pipeline complete!")
