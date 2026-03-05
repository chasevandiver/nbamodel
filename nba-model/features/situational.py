"""
Situational Feature Builder
Rest days, back-to-backs, travel, home court, revenge games, etc.
"""

import pandas as pd
import numpy as np
from geopy.distance import geodesic


# Approximate team arena coordinates
ARENA_COORDS = {
    "ATL": (33.757, -84.396), "BOS": (42.366, -71.062), "BKN": (40.683, -73.975),
    "CHA": (35.225, -80.839), "CHI": (41.881, -87.674), "CLE": (41.496, -81.688),
    "DAL": (32.790, -96.810), "DEN": (39.749, -105.007), "DET": (42.341, -83.055),
    "GSW": (37.768, -122.388), "HOU": (29.751, -95.362), "IND": (39.764, -86.156),
    "LAC": (34.043, -118.267), "LAL": (34.043, -118.267), "MEM": (35.138, -90.051),
    "MIA": (25.781, -80.188), "MIL": (43.045, -87.917), "MIN": (44.979, -93.276),
    "NOP": (29.949, -90.082), "NYK": (40.751, -73.994), "OKC": (35.463, -97.515),
    "ORL": (28.539, -81.384), "PHI": (39.901, -75.172), "PHX": (33.446, -112.071),
    "POR": (45.532, -122.667), "SAC": (38.580, -121.499), "SAS": (29.427, -98.438),
    "TOR": (43.643, -79.379), "UTA": (40.768, -111.901), "WAS": (38.898, -77.021),
}

# Denver altitude (feet above sea level) - impacts visiting teams
ALTITUDE_TEAMS = {"DEN": 5280}


class SituationalBuilder:

    def __init__(self, db_session):
        self.db = db_session

    def build(self, games_df: pd.DataFrame) -> pd.DataFrame:
        if games_df.empty:
            return pd.DataFrame()

        game_history = self._load_recent_games(games_df)
        rows = []

        for _, game in games_df.iterrows():
            gid = game["game_id"]
            gdate = pd.to_datetime(game["game_date"])
            home = game["home_team"]
            away = game["away_team"]
            row = {"game_id": gid}

            # === REST DAYS ===
            for team, prefix in [(home, "home"), (away, "away")]:
                last_game = self._last_game_date(game_history, team, gdate)
                if last_game:
                    rest = (gdate - last_game).days
                    row[f"{prefix}_rest_days"] = min(rest, 10)  # Cap at 10
                    row[f"{prefix}_b2b"] = 1 if rest == 1 else 0
                    row[f"{prefix}_3in4"] = 1 if rest <= 2 else 0
                else:
                    row[f"{prefix}_rest_days"] = 7
                    row[f"{prefix}_b2b"] = 0
                    row[f"{prefix}_3in4"] = 0

            row["rest_advantage"] = row["home_rest_days"] - row["away_rest_days"]
            row["b2b_advantage"] = row["away_b2b"] - row["home_b2b"]  # positive = home advantage

            # === TRAVEL DISTANCE ===
            away_last_location = self._last_game_location(game_history, away, gdate)
            if away_last_location and away in ARENA_COORDS:
                away_origin = ARENA_COORDS.get(away_last_location, ARENA_COORDS.get(away))
                home_arena = ARENA_COORDS[home]
                try:
                    row["away_travel_miles"] = geodesic(away_origin, home_arena).miles
                except:
                    row["away_travel_miles"] = 0
            else:
                row["away_travel_miles"] = 0

            # === HOME COURT / ALTITUDE ===
            row["home_court"] = 1  # Always 1 (home team perspective)
            row["altitude_game"] = 1 if home == "DEN" else 0
            row["altitude_feet"] = ALTITUDE_TEAMS.get(home, 0)

            # === REVENGE GAME ===
            last_h2h = self._last_h2h(game_history, home, away, gdate)
            if last_h2h is not None:
                row["home_revenge"] = 1 if last_h2h["loser"] == home else 0
                row["away_revenge"] = 1 if last_h2h["loser"] == away else 0
                row["days_since_h2h"] = (gdate - last_h2h["date"]).days
            else:
                row["home_revenge"] = 0
                row["away_revenge"] = 0
                row["days_since_h2h"] = 365

            # === MONTH / SEASON PHASE ===
            row["month"] = gdate.month
            row["day_of_week"] = gdate.dayofweek
            row["is_weekend"] = 1 if gdate.dayofweek >= 5 else 0

            # Season phase: 0=early, 1=mid, 2=late (game 1-20, 21-60, 61-82)
            home_gn = self._games_played(game_history, home, gdate)
            row["home_games_played"] = home_gn
            row["season_phase"] = 0 if home_gn <= 20 else (1 if home_gn <= 60 else 2)

            rows.append(row)

        return pd.DataFrame(rows)

    def _last_game_date(self, hist, team, before):
        prev = hist[
            ((hist["home_team"] == team) | (hist["away_team"] == team)) &
            (pd.to_datetime(hist["game_date"]) < before)
        ]
        if prev.empty:
            return None
        return pd.to_datetime(prev["game_date"].max())

    def _last_game_location(self, hist, team, before):
        """Return the city/team where the team last played."""
        prev = hist[
            ((hist["home_team"] == team) | (hist["away_team"] == team)) &
            (pd.to_datetime(hist["game_date"]) < before)
        ].sort_values("game_date", ascending=False)
        if prev.empty:
            return None
        last = prev.iloc[0]
        return last["home_team"]  # The home team = the location

    def _last_h2h(self, hist, home, away, before):
        h2h = hist[
            (((hist["home_team"] == home) & (hist["away_team"] == away)) |
             ((hist["home_team"] == away) & (hist["away_team"] == home))) &
            (pd.to_datetime(hist["game_date"]) < before)
        ].sort_values("game_date", ascending=False)
        if h2h.empty:
            return None
        last = h2h.iloc[0]
        loser = last["away_team"] if last["home_margin"] > 0 else last["home_team"]
        return {"date": pd.to_datetime(last["game_date"]), "loser": loser}

    def _games_played(self, hist, team, before):
        return len(hist[
            ((hist["home_team"] == team) | (hist["away_team"] == team)) &
            (pd.to_datetime(hist["game_date"]) < before)
        ])

    def _load_recent_games(self, games_df):
        from sqlalchemy import text
        min_date = pd.to_datetime(games_df["game_date"]).min() - pd.DateOffset(months=6)
        query = text("""
            SELECT game_id, game_date, home_team, away_team, home_margin
            FROM games WHERE game_date >= :min_date AND is_completed = TRUE
        """)
        try:
            return pd.read_sql(query, self.db.bind, params={"min_date": min_date.date()})
        except:
            return pd.DataFrame()
