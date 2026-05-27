-- models/marts/agg_team_performance.sql
-- Aggregated team performance statistics derived from match results.
-- One row per team per season.

WITH finished_matches AS (
    SELECT * FROM {{ ref('stg_matches') }}
    WHERE status = 'FINISHED'
),

home_stats AS (
    SELECT
        home_team_id              AS team_id,
        home_team_name            AS team_name,
        season,
        COUNT(*)                  AS home_games,
        SUM(CASE WHEN winner = 'HOME_TEAM' THEN 1 ELSE 0 END) AS home_wins,
        SUM(CASE WHEN winner = 'DRAW'      THEN 1 ELSE 0 END) AS home_draws,
        SUM(CASE WHEN winner = 'AWAY_TEAM' THEN 1 ELSE 0 END) AS home_losses,
        SUM(home_score_full_time) AS home_goals_scored,
        SUM(away_score_full_time) AS home_goals_conceded,
        AVG(total_goals)          AS home_avg_total_goals
    FROM finished_matches
    GROUP BY 1, 2, 3
),

away_stats AS (
    SELECT
        away_team_id              AS team_id,
        away_team_name            AS team_name,
        season,
        COUNT(*)                  AS away_games,
        SUM(CASE WHEN winner = 'AWAY_TEAM' THEN 1 ELSE 0 END) AS away_wins,
        SUM(CASE WHEN winner = 'DRAW'      THEN 1 ELSE 0 END) AS away_draws,
        SUM(CASE WHEN winner = 'HOME_TEAM' THEN 1 ELSE 0 END) AS away_losses,
        SUM(away_score_full_time) AS away_goals_scored,
        SUM(home_score_full_time) AS away_goals_conceded,
        AVG(total_goals)          AS away_avg_total_goals
    FROM finished_matches
    GROUP BY 1, 2, 3
),

combined AS (
    SELECT
        COALESCE(h.team_id,   a.team_id)   AS team_id,
        COALESCE(h.team_name, a.team_name) AS team_name,
        COALESCE(h.season,    a.season)    AS season,

        -- Overall
        COALESCE(h.home_games, 0) + COALESCE(a.away_games, 0)    AS total_games,
        COALESCE(h.home_wins, 0)  + COALESCE(a.away_wins, 0)     AS total_wins,
        COALESCE(h.home_draws, 0) + COALESCE(a.away_draws, 0)    AS total_draws,
        COALESCE(h.home_losses, 0)+ COALESCE(a.away_losses, 0)   AS total_losses,

        COALESCE(h.home_goals_scored,    0) + COALESCE(a.away_goals_scored,    0) AS goals_scored,
        COALESCE(h.home_goals_conceded,  0) + COALESCE(a.away_goals_conceded,  0) AS goals_conceded,

        -- Home
        COALESCE(h.home_games, 0)         AS home_games,
        COALESCE(h.home_wins, 0)          AS home_wins,
        COALESCE(h.home_goals_scored, 0)  AS home_goals_scored,
        COALESCE(h.home_goals_conceded, 0)AS home_goals_conceded,

        -- Away
        COALESCE(a.away_games, 0)         AS away_games,
        COALESCE(a.away_wins, 0)          AS away_wins,
        COALESCE(a.away_goals_scored, 0)  AS away_goals_scored,
        COALESCE(a.away_goals_conceded, 0)AS away_goals_conceded

    FROM home_stats h
    FULL OUTER JOIN away_stats a
        ON h.team_id = a.team_id AND h.season = a.season
)

SELECT
    team_id,
    team_name,
    season,
    total_games,
    total_wins,
    total_draws,
    total_losses,
    goals_scored,
    goals_conceded,
    goals_scored - goals_conceded                                  AS goal_difference,
    (total_wins * 3) + total_draws                                 AS points,

    -- Rates
    ROUND(100.0 * total_wins  / NULLIF(total_games, 0), 1)        AS win_rate_pct,
    ROUND(1.0   * goals_scored   / NULLIF(total_games, 0), 2)     AS goals_per_game,
    ROUND(1.0   * goals_conceded / NULLIF(total_games, 0), 2)     AS conceded_per_game,

    -- Home vs Away split
    home_games,
    home_wins,
    home_goals_scored,
    home_goals_conceded,
    away_games,
    away_wins,
    away_goals_scored,
    away_goals_conceded,

    ROUND(100.0 * home_wins / NULLIF(home_games, 0), 1)           AS home_win_rate_pct,
    ROUND(100.0 * away_wins / NULLIF(away_games, 0), 1)           AS away_win_rate_pct

FROM combined
ORDER BY points DESC, goal_difference DESC
