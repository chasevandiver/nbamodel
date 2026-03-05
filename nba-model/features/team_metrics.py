"""
Team Metrics Feature Builder
Computes season-to-date and rolling efficiency ratings for each game.
Uses data available PRIOR to game tip-off (no look-ahead bias).
"""

import pandas as pd
import numpy as np
from loguru import logger


EFFICIENCY_COLS = [
    "off_rtg", "def_rtg", "net_rtg", "pace", "efg_pct",
    "ts_pct", "tov_pct", "oreb_pct", "ft_rate", "fg3a_rate",
]


class TeamMetricsBuilder:

    def __init__(self, db_session):
        self.db = db_session

    def build(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """
        For each game, compute rolling efficiency stats for both teams.
        Returns DataFrame indexed by game_id with prefixed columns:
          home_off_rtg, home_def_rtg, ..., away_off_rtg, ...
          diff_off_rtg (home - away), etc.
        """
        if games_df.empty:
            return pd.DataFrame()

        # Load all team game stats
        all_stats = self._load_team_stats(games_df)
        if all_stats.empty:
            return pd.DataFrame()

        rows = []
        for _, game in games_df.iterrows():
            gid = game["game_id"]
            gdate = pd.to_datetime(game["game_date"])
            home = game["home_team"]
            away = game["away_team"]

            home_stats = self._get_rolling_stats(all_stats, home, gdate)
            away_stats = self._get_rolling_stats(all_stats, away, gdate)

            row = {"game_id": gid}

            for col in EFFICIENCY_COLS:
                row[f"home_{col}"] = home_stats.get(f"{col}_season", np.nan)
                row[f"away_{col}"] = away_stats.get(f"{col}_season", np.nan)
                row[f"diff_{col}"] = row[f"home_{col}"] - row[f"away_{col}"]

            # Pythagorean expectation
            row["home_pythagorean"] = self._pythagorean(
                home_stats.get("off_rtg_season", 105),
                home_stats.get("def_rtg_season", 105),
            )
            row["away_pythagorean"] = self._pythagorean(
                away_stats.get("off_rtg_season", 105),
                away_stats.get("def_rtg_season", 105),
            )
            row["diff_pythagorean"] = row["home_pythagorean"] - row["away_pythagorean"]

            # Adjusted ratings (vs SOS)
            row["home_adj_net_rtg"] = home_stats.get("adj_net_rtg", np.nan)
            row["away_adj_net_rtg"] = away_stats.get("adj_net_rtg", np.nan)
            row["diff_adj_net_rtg"] = row["home_adj_net_rtg"] - row["away_adj_net_rtg"]

            rows.append(row)

        return pd.DataFrame(rows)

    def _get_rolling_stats(self, all_stats: pd.DataFrame, team: str, before_date) -> dict:
        """Compute season-to-date averages for a team before a given date."""
        team_games = all_stats[
            (all_stats["team"] == team) &
            (pd.to_datetime(all_stats["game_date"]) < before_date)
        ].sort_values("game_date")

        if team_games.empty:
            return {}

        result = {}
        for col in EFFICIENCY_COLS:
            if col in team_games.columns:
                result[f"{col}_season"] = team_games[col].mean()

        # Strength of schedule: avg opponent net rating
        opp_net_rtgs = []
        for _, row in team_games.iterrows():
            opp = row["opponent"]
            opp_games = all_stats[
                (all_stats["team"] == opp) &
                (pd.to_datetime(all_stats["game_date"]) < pd.to_datetime(row["game_date"]))
            ]
            if not opp_games.empty and "net_rtg" in opp_games.columns:
                opp_net_rtgs.append(opp_games["net_rtg"].mean())

        sos = np.mean(opp_net_rtgs) if opp_net_rtgs else 0.0
        net_rtg = result.get("net_rtg_season", 0.0)
        result["adj_net_rtg"] = net_rtg - sos * 0.5  # simplified adjustment
        result["sos"] = sos

        return result

    def _load_team_stats(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """Load relevant team game stats from DB."""
        from sqlalchemy import text
        min_date = pd.to_datetime(games_df["game_date"]).min() - pd.DateOffset(years=1)
        max_date = pd.to_datetime(games_df["game_date"]).max()
        query = text("""
            SELECT tgs.*, g.game_date, g.home_team, g.away_team,
                   CASE WHEN tgs.team = g.home_team THEN g.away_team ELSE g.home_team END as opponent
            FROM team_game_stats tgs
            JOIN games g ON g.game_id = tgs.game_id
            WHERE g.game_date BETWEEN :min_date AND :max_date
        """)
        try:
            return pd.read_sql(query, self.db.bind, params={
                "min_date": min_date.date(),
                "max_date": max_date.date(),
            })
        except Exception as e:
            logger.warning(f"Could not load team stats: {e}")
            return pd.DataFrame()

    @staticmethod
    def _pythagorean(off_rtg: float, def_rtg: float, exp: float = 13.91) -> float:
        """NBA Pythagorean win expectation."""
        if def_rtg == 0:
            return 0.5
        return off_rtg**exp / (off_rtg**exp + def_rtg**exp)
