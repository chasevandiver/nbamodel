"""
Recent Form Feature Builder
Rolling windows: last 3, 5, 10 games.
"""

import pandas as pd
import numpy as np


FORM_WINDOWS = [3, 5, 10]


class FormBuilder:

    def __init__(self, db_session):
        self.db = db_session

    def build(self, games_df: pd.DataFrame) -> pd.DataFrame:
        if games_df.empty:
            return pd.DataFrame()

        all_stats = self._load_game_results(games_df)
        rows = []

        for _, game in games_df.iterrows():
            gid = game["game_id"]
            gdate = pd.to_datetime(game["game_date"])
            row = {"game_id": gid}

            for team, prefix in [(game["home_team"], "home"), (game["away_team"], "away")]:
                team_hist = all_stats[
                    (all_stats["team"] == team) &
                    (pd.to_datetime(all_stats["game_date"]) < gdate)
                ].sort_values("game_date", ascending=False)

                for window in FORM_WINDOWS:
                    window_games = team_hist.head(window)
                    if window_games.empty:
                        for metric in ["off_rtg", "def_rtg", "net_rtg", "margin", "ats_cover"]:
                            row[f"{prefix}_L{window}_{metric}"] = np.nan
                        continue

                    row[f"{prefix}_L{window}_off_rtg"] = window_games["off_rtg"].mean()
                    row[f"{prefix}_L{window}_def_rtg"] = window_games["def_rtg"].mean()
                    row[f"{prefix}_L{window}_net_rtg"] = window_games["net_rtg"].mean()
                    row[f"{prefix}_L{window}_margin"] = window_games["margin"].mean()
                    row[f"{prefix}_L{window}_ats_cover"] = window_games["covered_spread"].mean()

            # Differentials
            for window in FORM_WINDOWS:
                for metric in ["off_rtg", "def_rtg", "net_rtg", "margin"]:
                    h = row.get(f"home_L{window}_{metric}", np.nan)
                    a = row.get(f"away_L{window}_{metric}", np.nan)
                    row[f"diff_L{window}_{metric}"] = h - a if not (np.isnan(h) or np.isnan(a)) else np.nan

            rows.append(row)

        return pd.DataFrame(rows)

    def _load_game_results(self, games_df):
        from sqlalchemy import text
        min_date = pd.to_datetime(games_df["game_date"]).min() - pd.DateOffset(months=4)
        query = text("""
            SELECT
                tgs.team, g.game_date, tgs.off_rtg, tgs.def_rtg, tgs.net_rtg,
                CASE WHEN tgs.is_home THEN g.home_margin ELSE -g.home_margin END as margin,
                CASE WHEN o.close_spread IS NOT NULL THEN
                    CASE WHEN tgs.is_home THEN
                        CASE WHEN g.home_margin + o.close_spread > 0 THEN 1.0 ELSE 0.0 END
                    ELSE
                        CASE WHEN -g.home_margin - o.close_spread > 0 THEN 1.0 ELSE 0.0 END
                    END
                ELSE NULL END as covered_spread
            FROM team_game_stats tgs
            JOIN games g ON g.game_id = tgs.game_id
            LEFT JOIN odds o ON o.game_id = tgs.game_id AND o.book = 'pinnacle'
            WHERE g.is_completed = TRUE AND g.game_date >= :min_date
        """)
        try:
            return pd.read_sql(query, self.db.bind, params={"min_date": min_date.date()})
        except:
            return pd.DataFrame()
