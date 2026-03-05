"""
Bayesian ELO Rating System
Maintains offensive/defensive ratings for every team, updated after each game.
Provides a baseline prediction independent of ML models.
"""

import pandas as pd
import numpy as np
from loguru import logger
from datetime import date


INITIAL_ELO = 1500.0
K_FACTOR = 20.0          # Sensitivity of rating updates
HOME_COURT_ELO = 75.0    # ELO points for home court advantage
SEASON_REVERSION = 0.33  # Revert toward mean at season start (33%)
MEAN_ELO = 1500.0


class EloSystem:
    """
    Three-dimensional ELO: overall, offensive, defensive.
    - Overall ELO: predicts win probability
    - Offensive ELO: tracks scoring efficiency
    - Defensive ELO: tracks limiting opponent efficiency
    """

    def __init__(self, k=K_FACTOR, home_adv=HOME_COURT_ELO):
        self.k = k
        self.home_adv = home_adv
        self.ratings: dict = {}    # team -> {elo, off_elo, def_elo, last_updated}
        self.history: list = []    # [(date, team, elo, off_elo, def_elo)]

    def initialize_teams(self, teams: list):
        for team in teams:
            self.ratings[team] = {
                "elo": INITIAL_ELO,
                "off_elo": INITIAL_ELO,
                "def_elo": INITIAL_ELO,
                "last_updated": None,
            }

    def season_reset(self, teams: list = None):
        """Apply mean reversion at start of each season."""
        targets = teams or list(self.ratings.keys())
        for team in targets:
            if team in self.ratings:
                curr = self.ratings[team]["elo"]
                self.ratings[team]["elo"] = curr + SEASON_REVERSION * (MEAN_ELO - curr)
                curr_off = self.ratings[team]["off_elo"]
                self.ratings[team]["off_elo"] = curr_off + SEASON_REVERSION * (MEAN_ELO - curr_off)
                curr_def = self.ratings[team]["def_elo"]
                self.ratings[team]["def_elo"] = curr_def + SEASON_REVERSION * (MEAN_ELO - curr_def)

    def get_rating(self, team: str) -> dict:
        if team not in self.ratings:
            self.ratings[team] = {
                "elo": INITIAL_ELO, "off_elo": INITIAL_ELO,
                "def_elo": INITIAL_ELO, "last_updated": None
            }
        return self.ratings[team]

    def predict_margin(self, home_team: str, away_team: str) -> float:
        """
        Predict expected home margin from ELO ratings.
        ~25 ELO points = 1 point of margin
        """
        home_elo = self.get_rating(home_team)["elo"] + self.home_adv
        away_elo = self.get_rating(away_team)["elo"]
        elo_diff = home_elo - away_elo
        return elo_diff / 28.0  # Calibrated conversion factor

    def predict_win_prob(self, home_team: str, away_team: str) -> float:
        """Return P(home team wins)."""
        home_elo = self.get_rating(home_team)["elo"] + self.home_adv
        away_elo = self.get_rating(away_team)["elo"]
        return 1.0 / (1.0 + 10 ** ((away_elo - home_elo) / 400.0))

    def update(self, home_team: str, away_team: str,
               home_score: int, away_score: int,
               home_off_rtg: float = None, home_def_rtg: float = None,
               game_date=None):
        """Update ELO ratings after a game result."""
        home_r = self.get_rating(home_team)
        away_r = self.get_rating(away_team)

        home_elo_adj = home_r["elo"] + self.home_adv
        expected_home = 1.0 / (1.0 + 10 ** ((away_r["elo"] - home_elo_adj) / 400.0))
        actual_home = 1.0 if home_score > away_score else 0.0

        # Margin multiplier (larger margins → larger updates, capped)
        margin = abs(home_score - away_score)
        margin_mult = np.log(margin + 1) / np.log(14)  # Calibrated
        margin_mult = min(margin_mult, 2.0)

        delta = self.k * margin_mult * (actual_home - expected_home)

        self.ratings[home_team]["elo"] = home_r["elo"] + delta
        self.ratings[away_team]["elo"] = away_r["elo"] - delta

        # Update offensive/defensive ELO if efficiency data available
        if home_off_rtg and home_def_rtg:
            league_avg = 113.0
            off_actual = 1.0 if home_off_rtg > league_avg else 0.0
            def_actual = 1.0 if home_def_rtg < league_avg else 0.0
            self.ratings[home_team]["off_elo"] += self.k * 0.5 * (off_actual - 0.5)
            self.ratings[home_team]["def_elo"] += self.k * 0.5 * (def_actual - 0.5)
            self.ratings[away_team]["off_elo"] += self.k * 0.5 * (def_actual - 0.5)
            self.ratings[away_team]["def_elo"] += self.k * 0.5 * (off_actual - 0.5)

        if game_date:
            for team, is_home in [(home_team, True), (away_team, False)]:
                r = self.ratings[team]
                self.history.append({
                    "date": game_date, "team": team,
                    "elo": r["elo"], "off_elo": r["off_elo"], "def_elo": r["def_elo"]
                })
            self.ratings[home_team]["last_updated"] = game_date
            self.ratings[away_team]["last_updated"] = game_date

    def fit_historical(self, games_df: pd.DataFrame):
        """
        Train ELO on historical game results.
        games_df must have: game_date, home_team, away_team, home_score, away_score, season
        """
        logger.info(f"Fitting ELO on {len(games_df)} historical games...")
        games_sorted = games_df.sort_values("game_date").reset_index(drop=True)

        current_season = None
        all_teams = set(games_df["home_team"].unique()) | set(games_df["away_team"].unique())
        self.initialize_teams(list(all_teams))

        for _, row in games_sorted.iterrows():
            season = row.get("season")
            if season != current_season:
                if current_season is not None:
                    self.season_reset()
                current_season = season

            self.update(
                home_team=row["home_team"],
                away_team=row["away_team"],
                home_score=int(row["home_score"]) if pd.notna(row["home_score"]) else 0,
                away_score=int(row["away_score"]) if pd.notna(row["away_score"]) else 0,
                game_date=row["game_date"],
            )

        logger.info(f"ELO fitting complete. Top 5 teams:")
        sorted_ratings = sorted(self.ratings.items(), key=lambda x: x[1]["elo"], reverse=True)
        for team, r in sorted_ratings[:5]:
            logger.info(f"  {team}: {r['elo']:.1f}")

    def get_ratings_df(self) -> pd.DataFrame:
        """Return current ratings as DataFrame."""
        rows = []
        for team, r in self.ratings.items():
            rows.append({
                "team": team,
                "elo": r["elo"],
                "off_elo": r["off_elo"],
                "def_elo": r["def_elo"],
                "last_updated": r["last_updated"],
            })
        return pd.DataFrame(rows).sort_values("elo", ascending=False)

    def add_elo_features(self, games_df: pd.DataFrame) -> pd.DataFrame:
        """
        Add ELO-derived features to a games DataFrame.
        Computes ELO as of game_date (look-ahead safe).
        """
        history_df = pd.DataFrame(self.history)
        if history_df.empty:
            return games_df

        rows = []
        for _, game in games_df.iterrows():
            gdate = pd.to_datetime(game["game_date"])
            home = game["home_team"]
            away = game["away_team"]

            # Get ELO as of game date
            home_hist = history_df[
                (history_df["team"] == home) &
                (pd.to_datetime(history_df["date"]) < gdate)
            ]
            away_hist = history_df[
                (history_df["team"] == away) &
                (pd.to_datetime(history_df["date"]) < gdate)
            ]

            home_elo = home_hist["elo"].iloc[-1] if not home_hist.empty else INITIAL_ELO
            away_elo = away_hist["elo"].iloc[-1] if not away_hist.empty else INITIAL_ELO

            elo_diff = home_elo + self.home_adv - away_elo
            win_prob = 1.0 / (1.0 + 10 ** (-elo_diff / 400.0))

            rows.append({
                "game_id": game["game_id"],
                "home_elo": home_elo,
                "away_elo": away_elo,
                "elo_diff": elo_diff,
                "elo_win_prob": win_prob,
                "elo_predicted_margin": elo_diff / 28.0,
            })

        return pd.DataFrame(rows)
