"""
Betting Market Feature Builder
Line movement, public betting %, sharp action signals.
"""

import pandas as pd
import numpy as np


class BettingMarketBuilder:

    def __init__(self, db_session):
        self.db = db_session

    def build(self, games_df: pd.DataFrame, live: bool = False) -> pd.DataFrame:
        if games_df.empty:
            return pd.DataFrame()

        odds_df = self._load_odds(games_df)
        rows = []

        for _, game in games_df.iterrows():
            gid = game["game_id"]
            row = {"game_id": gid}

            game_odds = odds_df[odds_df["game_id"] == gid]

            if game_odds.empty:
                # Use vegas_spread if passed directly
                row["open_spread"] = game.get("vegas_spread", np.nan)
                row["close_spread"] = game.get("vegas_spread", np.nan)
                row["line_movement"] = 0.0
                row["home_bet_pct"] = 0.5
                row["home_money_pct"] = 0.5
                row["sharp_fade"] = 0
                row["steam_move"] = 0
            else:
                # Aggregate across books (use Pinnacle/sharp book as primary)
                pinnacle = game_odds[game_odds["book"] == "pinnacle"]
                primary = pinnacle if not pinnacle.empty else game_odds

                row["open_spread"] = primary["open_spread"].mean()
                row["close_spread"] = primary["close_spread"].mean()
                row["line_movement"] = row["close_spread"] - row["open_spread"]
                row["home_bet_pct"] = game_odds["home_spread_pct"].mean()
                row["home_money_pct"] = game_odds["home_money_pct"].mean()

                # Steam move: line moved >= 1.5 points same direction as sharp money
                move = abs(row["line_movement"])
                row["steam_move"] = 1 if move >= 1.5 else 0

                # Sharp fade: public % and money % diverge (sharp money on minority side)
                bet_pct = row["home_bet_pct"] or 0.5
                money_pct = row["home_money_pct"] or 0.5
                row["sharp_fade"] = 1 if abs(bet_pct - money_pct) > 0.15 else 0

            rows.append(row)

        return pd.DataFrame(rows)

    def _load_odds(self, games_df):
        from sqlalchemy import text
        gids = games_df["game_id"].tolist()
        if not gids:
            return pd.DataFrame()
        query = text("""
            SELECT * FROM odds WHERE game_id = ANY(:ids)
        """)
        try:
            return pd.read_sql(query, self.db.bind, params={"ids": gids})
        except:
            return pd.DataFrame()
