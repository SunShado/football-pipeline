-- models/staging/stg_matches.sql
-- Clean and standardise raw match data

WITH source AS (
    SELECT * FROM raw_matches
),

renamed AS (
    SELECT
        match_id,
        season,
        CAST(utc_date AS TIMESTAMP WITH TIME ZONE) AS match_datetime_utc,
        DATE_TRUNC('day', utc_date)                AS match_date,
        EXTRACT(HOUR FROM utc_date)                AS kick_off_hour,
        status,
        matchday,
        COALESCE(stage, 'REGULAR_SEASON')          AS stage,

        home_team_id,
        home_team_name,
        away_team_id,
        away_team_name,

        home_score_full_time,
        away_score_full_time,
        home_score_half_time,
        away_score_half_time,

        -- Derived second half scores
        CASE
            WHEN home_score_full_time IS NOT NULL
             AND home_score_half_time IS NOT NULL
            THEN home_score_full_time - home_score_half_time
        END AS home_score_second_half,

        CASE
            WHEN away_score_full_time IS NOT NULL
             AND away_score_half_time IS NOT NULL
            THEN away_score_full_time - away_score_half_time
        END AS away_score_second_half,

        -- Total goals in match
        CASE
            WHEN home_score_full_time IS NOT NULL
            THEN home_score_full_time + away_score_full_time
        END AS total_goals,

        -- Goal difference
        CASE
            WHEN home_score_full_time IS NOT NULL
            THEN home_score_full_time - away_score_full_time
        END AS home_goal_difference,

        winner,
        COALESCE(duration, 'REGULAR') AS duration,
        ingested_at

    FROM source
    WHERE status IN ('FINISHED', 'SCHEDULED', 'IN_PLAY', 'PAUSED', 'POSTPONED')
)

SELECT * FROM renamed
