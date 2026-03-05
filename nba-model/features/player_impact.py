"""
Player Impact Feature Builder
Estimates team strength adjustment based on injury reports and on/off splits.
"""

import pandas as pd
import numpy as np
from loguru import logger


# Approximate points-above-replacement per 48 minutes for tiers of players
PLAYER_IMPACT_TIERS = {
    "superstar": 8.0,    # MVP-caliber: LeBron, Giannis, etc.
    "allstar": 4.5,
    "starter": 2.0,
    "rotation": 0.5,
    "bench": -0.5,
}

# Hardcoded tier map (would be updated from DB / external source)
# In production: auto-classify by APM / BPM / RAPTOR rankings
PLAYER_TIERS = {}  # player_id -> tier string


class PlayerImpactBuilder:

    def __init__(self, db_session):
        self.db = db_session

    def build(self, games_df: pd.DataFrame) -> pd.DataFrame:
        if games_df.empty:
            return pd.DataFrame()

        injuries = self._load_injuries(games_df)
        player_ratings = self._load_player_ratings(games_df)
        rows = []

        for _, game in games_df.iterrows():
            gid = game["game_id"]
            gdate = pd.to_datetime(game["game_date"])
            row = {"game_id": gid}

            for team, prefix in [(game["home_team"], "home"), (game["away_team"], "away")]:
                team_injuries = injuries[
                    (injuries["team"] == team) &
                    (pd.to_datetime(injuries["report_date"]) <= gdate) &
                    (injuries["status"].isin(["Out", "Doubtful"]))
                ]

                team_ratings = player_ratings[player_ratings["team"] == team]

                # Total team strength at full health
                total_strength = team_ratings["bpm_per48"].sum() if not team_ratings.empty else 0

                # Impact of missing players
                missing_impact = 0.0
                missing_count = 0
                missing_superstar = 0
                missing_allstar = 0

                for _, inj in team_injuries.iterrows():
                    pid = inj["player_id"]
                    player_data = team_ratings[team_ratings["player_id"] == pid]
                    if not player_data.empty:
                        impact = player_data["bpm_per48"].values[0]
                        missing_impact += max(impact, 0)  # Only count positive contributors
                        tier = self._get_tier(impact)
                        if tier == "superstar":
                            missing_superstar += 1
                        elif tier == "allstar":
                            missing_allstar += 1
                        missing_count += 1
                    elif inj.get("estimated_impact"):
                        missing_impact += inj["estimated_impact"]

                row[f"{prefix}_missing_impact"] = missing_impact
                row[f"{prefix}_missing_count"] = missing_count
                row[f"{prefix}_missing_superstar"] = missing_superstar
                row[f"{prefix}_missing_allstar"] = missing_allstar
                row[f"{prefix}_roster_strength"] = total_strength - missing_impact

            row["diff_roster_strength"] = row["home_roster_strength"] - row["away_roster_strength"]
            row["diff_missing_impact"] = row["away_missing_impact"] - row["home_missing_impact"]
            rows.append(row)

        return pd.DataFrame(rows)

    def _get_tier(self, bpm: float) -> str:
        if bpm >= 6: return "superstar"
        if bpm >= 3: return "allstar"
        if bpm >= 0: return "starter"
        if bpm >= -2: return "rotation"
        return "bench"

    def _load_injuries(self, games_df):
        from sqlalchemy import text
        max_date = pd.to_datetime(games_df["game_date"]).max()
        min_date = pd.to_datetime(games_df["game_date"]).min() - pd.DateOffset(days=2)
        query = text("""
            SELECT * FROM injury_reports
            WHERE report_date BETWEEN :min_date AND :max_date
        """)
        try:
            return pd.read_sql(query, self.db.bind, params={
                "min_date": min_date.date(), "max_date": max_date.date()
            })
        except:
            return pd.DataFrame(columns=["team", "player_id", "report_date", "status", "estimated_impact"])

    def _load_player_ratings(self, games_df):
        from sqlalchemy import text
        query = text("""
            SELECT DISTINCT ON (player_id) player_id, player_name, team,
                   COALESCE(bpm, 0) as bpm_per48
            FROM player_games pg
            JOIN games g ON g.game_id = pg.game_id
            WHERE g.season = (SELECT MAX(season) FROM games)
            ORDER BY player_id, g.game_date DESC
        """)
        try:
            return pd.read_sql(query, self.db.bind)
        except:
            return pd.DataFrame(columns=["player_id", "player_name", "team", "bpm_per48"])
