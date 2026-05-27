-- models/staging/stg_standings.sql
-- Clean and standardise raw standings data

WITH source AS (
    SELECT * FROM raw_standings
    WHERE table_type = 'TOTAL'  -- focus on overall standings
),

cleaned AS (
    SELECT
        season,
        position,
        team_id,
        team_name,
        COALESCE(team_short_name, team_name) AS team_display_name,
        played_games,
        won,
        draw,
        lost,
        points,
        goals_for,
        goals_against,
        goal_difference,
        form,
        stage,

        -- Win/draw/loss percentages
        ROUND(100.0 * won  / NULLIF(played_games, 0), 1) AS win_pct,
        ROUND(100.0 * draw / NULLIF(played_games, 0), 1) AS draw_pct,
        ROUND(100.0 * lost / NULLIF(played_games, 0), 1) AS loss_pct,

        -- Points per game
        ROUND(1.0 * points / NULLIF(played_games, 0), 2) AS points_per_game,

        -- Goals per game
        ROUND(1.0 * goals_for     / NULLIF(played_games, 0), 2) AS goals_per_game,
        ROUND(1.0 * goals_against / NULLIF(played_games, 0), 2) AS conceded_per_game,

        -- Form: last 5 results as array-like string
        -- Parse wins from form string (e.g. "W,W,D,L,W")
        (LENGTH(form) - LENGTH(REPLACE(COALESCE(form,''), 'W', ''))) AS form_wins,

        ingested_at
    FROM source
)

SELECT * FROM cleaned
ORDER BY position
