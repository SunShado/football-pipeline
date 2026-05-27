"""
dashboard/app.py
─────────────────
Streamlit dashboard for Football Analytics.

Run locally:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import os

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="FootballFlow Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

DUCKDB_PATH = os.getenv("DUCKDB_PATH", "data/processed/football.duckdb")

# ── Data loading ──────────────────────────────────────────────────────────────


@st.cache_data(ttl=3600)
def load_data():
    """Load all required tables from DuckDB."""
    if not os.path.exists(DUCKDB_PATH):
        return None

    conn = duckdb.connect(DUCKDB_PATH, read_only=True)
    data = {
        "standings": conn.execute(
            "SELECT * FROM raw_standings WHERE table_type = 'TOTAL' ORDER BY position"
        ).df(),
        "matches": conn.execute(
            "SELECT * FROM raw_matches WHERE status = 'FINISHED' ORDER BY utc_date DESC"
        ).df(),
        "scorers": conn.execute(
            "SELECT * FROM raw_scorers ORDER BY goals DESC"
        ).df(),
        "teams": conn.execute("SELECT * FROM raw_teams").df(),
    }
    conn.close()
    return data


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚽ FootballFlow")
    st.markdown("---")

    data = load_data()

    if data is None:
        st.error("No data found. Run the pipeline first:\n```\nmake pipeline\n```")
        st.stop()

    page = st.radio(
        "Navigation",
        ["🏆 League Table", "⚔️ Match Results", "🥅 Top Scorers", "📊 Team Stats", "🤖 ML Predictions"],
    )

    if not data["standings"].empty:
        seasons = sorted(data["standings"]["season"].unique(), reverse=True)
        selected_season = st.selectbox("Season", seasons)
    else:
        selected_season = 2024

    st.markdown("---")
    if not data["standings"].empty:
        last_updated = pd.to_datetime(data["standings"]["ingested_at"]).max()
        st.caption(f"Last updated: {last_updated.strftime('%d %b %Y %H:%M')}")
    st.caption("Data: football-data.org")


# ── Helper ────────────────────────────────────────────────────────────────────


def form_badge(form_str: str) -> str:
    """Convert form string 'W,D,L,W,W' to coloured emoji."""
    if not form_str or pd.isna(form_str):
        return ""
    mapping = {"W": "🟢", "D": "🟡", "L": "🔴"}
    return " ".join(mapping.get(r, "⚪") for r in form_str.split(","))


# ── Pages ─────────────────────────────────────────────────────────────────────

if page == "🏆 League Table":
    st.title("🏆 League Table")

    standings = data["standings"][data["standings"]["season"] == selected_season].copy()

    if standings.empty:
        st.info("No standings data available. Run the pipeline to fetch data.")
    else:
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        leader = standings.iloc[0]
        with col1:
            st.metric("Leader", leader["team_name"])
        with col2:
            st.metric("Points (1st)", int(leader["points"]))
        with col3:
            matches_played = int(standings["played_games"].max())
            st.metric("Matchday", matches_played)
        with col4:
            total_goals = int(standings["goals_for"].sum())
            st.metric("Total Goals", total_goals)

        st.markdown("---")

        # Table display
        display_cols = [
            "position", "team_name", "played_games",
            "won", "draw", "lost",
            "goals_for", "goals_against", "goal_difference",
            "points", "form",
        ]
        display = standings[display_cols].copy()
        display.columns = [
            "Pos", "Team", "P", "W", "D", "L", "GF", "GA", "GD", "Pts", "Form"
        ]
        display["Form"] = display["Form"].apply(form_badge)

        # Highlight top 4 and relegation zone
        def highlight_rows(row):
            pos = row["Pos"]
            if pos <= 4:
                return ["background-color: #1a3a2e"] * len(row)
            elif pos >= len(display) - 2:
                return ["background-color: #3a1a1a"] * len(row)
            return [""] * len(row)

        st.dataframe(
            display.style.apply(highlight_rows, axis=1),
            use_container_width=True,
            hide_index=True,
        )

        # Points bar chart
        fig = px.bar(
            standings.head(20),
            x="team_name",
            y="points",
            color="points",
            color_continuous_scale="Greens",
            title="Points by Team",
            labels={"team_name": "Team", "points": "Points"},
        )
        fig.update_layout(
            xaxis_tickangle=-45,
            coloraxis_showscale=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)


elif page == "⚔️ Match Results":
    st.title("⚔️ Match Results")

    matches = data["matches"][
        data["matches"]["season"] == selected_season
    ].copy()

    if matches.empty:
        st.info("No match data available.")
    else:
        # Recent results
        st.subheader("Recent Results")
        recent = matches.head(10)[
            ["utc_date", "home_team_name", "home_score_full_time",
             "away_score_full_time", "away_team_name", "matchday"]
        ].copy()
        recent["utc_date"] = pd.to_datetime(recent["utc_date"]).dt.strftime("%d %b")
        recent.columns = ["Date", "Home", "HG", "AG", "Away", "MD"]
        st.dataframe(recent, use_container_width=True, hide_index=True)

        # Goals per matchday
        goals_by_day = (
            matches.groupby("matchday")
            .agg(total_goals=("home_score_full_time", "sum"))
            .reset_index()
        )
        goals_by_day["total_goals"] += matches.groupby("matchday")[
            "away_score_full_time"
        ].sum().values

        fig = px.line(
            goals_by_day,
            x="matchday",
            y="total_goals",
            title="Total Goals per Matchday",
            markers=True,
            labels={"matchday": "Matchday", "total_goals": "Goals"},
        )
        fig.update_traces(line_color="#00d084")
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)


elif page == "🥅 Top Scorers":
    st.title("🥅 Top Scorers")

    scorers = data["scorers"][
        data["scorers"]["season"] == selected_season
    ].head(15)

    if scorers.empty:
        st.info("No scorer data available.")
    else:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="Goals",
            x=scorers["player_name"],
            y=scorers["goals"],
            marker_color="#00d084",
        ))
        fig.add_trace(go.Bar(
            name="Assists",
            x=scorers["player_name"],
            y=scorers["assists"],
            marker_color="#0066cc",
        ))
        fig.update_layout(
            barmode="group",
            title="Top Scorers: Goals & Assists",
            xaxis_tickangle=-45,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

        display = scorers[
            ["rank", "player_name", "team_name", "goals", "assists", "penalties", "played_matches"]
        ].copy()
        display.columns = ["#", "Player", "Team", "Goals", "Assists", "Pens", "Apps"]
        st.dataframe(display, use_container_width=True, hide_index=True)


elif page == "🤖 ML Predictions":
    st.title("🤖 ML Match Outcome Predictor")
    st.markdown(
        "Enter pre-match features to get win/draw/loss probabilities. "
        "Powered by an XGBoost/Random Forest ensemble trained on historical Premier League data."
    )

    import httpx
    API_URL = os.getenv("PREDICTION_API_URL", "http://localhost:8000")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🏠 Home Team")
        home_form_pts = st.slider("Form (avg pts, last 5)", 0.0, 3.0, 2.0, 0.1)
        home_form_gf  = st.slider("Goals scored (avg, last 5)", 0.0, 5.0, 1.8, 0.1)
        home_form_ga  = st.slider("Goals conceded (avg, last 5)", 0.0, 5.0, 1.0, 0.1)
        home_days_rest = st.slider("Days rest", 1, 20, 7)

    with col2:
        st.subheader("✈️ Away Team")
        away_form_pts = st.slider("Form (avg pts, last 5) ", 0.0, 3.0, 1.4, 0.1)
        away_form_gf  = st.slider("Goals scored (avg, last 5) ", 0.0, 5.0, 1.2, 0.1)
        away_form_ga  = st.slider("Goals conceded (avg, last 5) ", 0.0, 5.0, 1.4, 0.1)
        away_days_rest = st.slider("Days rest ", 1, 20, 4)

    st.markdown("---")
    col3, col4 = st.columns(2)
    with col3:
        h2h_win_rate   = st.slider("H2H home win rate", 0.0, 1.0, 0.5, 0.05)
        h2h_games      = st.slider("H2H games played", 0, 20, 8)
    with col4:
        season_stage   = st.selectbox("Season stage", [0, 1, 2], format_func=lambda x: ["Early", "Mid", "Late"][x])
        matchday       = st.slider("Matchday", 1, 38, 20)

    if st.button("🔮 Predict", type="primary"):
        payload = {
            "home_form_pts": home_form_pts,
            "home_form_gf": home_form_gf,
            "home_form_ga": home_form_ga,
            "away_form_pts": away_form_pts,
            "away_form_gf": away_form_gf,
            "away_form_ga": away_form_ga,
            "form_pts_diff": round(home_form_pts - away_form_pts, 2),
            "form_gf_diff":  round(home_form_gf - away_form_gf, 2),
            "h2h_home_win_rate": h2h_win_rate,
            "h2h_total_games": h2h_games,
            "home_days_rest": home_days_rest,
            "away_days_rest": away_days_rest,
            "season_stage": season_stage,
            "matchday": matchday,
        }
        try:
            r = httpx.post(f"{API_URL}/predict", json=payload, timeout=5)
            r.raise_for_status()
            result = r.json()

            probs = result["probabilities"]
            outcome = result["predicted_outcome"]
            confidence = result["confidence"]

            st.success(f"**Predicted: {outcome}** (confidence: {confidence:.0%})")

            fig = go.Figure(go.Bar(
                x=["Home Win", "Draw", "Away Win"],
                y=[probs["home_win"], probs["draw"], probs["away_win"]],
                marker_color=["#2ecc71", "#f39c12", "#e74c3c"],
                text=[f"{v:.1%}" for v in [probs["home_win"], probs["draw"], probs["away_win"]]],
                textposition="outside",
            ))
            fig.update_layout(
                yaxis_range=[0, 1],
                title="Outcome Probabilities",
                yaxis_tickformat=".0%",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.caption(f"Model: {result.get('model_version', 'unknown')} | "
                       "See `model_cards/match_predictor_card.md` for limitations.")

        except httpx.ConnectError:
            st.warning(
                "⚠️ Prediction API not running. Start it with:\n"
                "```\nuvicorn api.serve:app --port 8000\n```"
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")
    st.title("📊 Team Stats")

    standings = data["standings"][data["standings"]["season"] == selected_season]
    matches = data["matches"][data["matches"]["season"] == selected_season]

    if standings.empty:
        st.info("No data available.")
    else:
        # Attack vs Defence scatter
        fig = px.scatter(
            standings,
            x="goals_against",
            y="goals_for",
            text="team_name",
            size="points",
            color="points",
            color_continuous_scale="RdYlGn",
            title="Attack vs Defence (bubble size = points)",
            labels={"goals_for": "Goals Scored", "goals_against": "Goals Conceded"},
        )
        fig.update_traces(textposition="top center")
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        # W/D/L breakdown
        top10 = standings.head(10)
        fig2 = go.Figure()
        for result, color in [("won", "#2ecc71"), ("draw", "#f39c12"), ("lost", "#e74c3c")]:
            fig2.add_trace(go.Bar(
                name=result.capitalize(),
                x=top10["team_name"],
                y=top10[result],
                marker_color=color,
            ))
        fig2.update_layout(
            barmode="stack",
            title="Win / Draw / Loss Breakdown (Top 10)",
            xaxis_tickangle=-30,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig2, use_container_width=True)
