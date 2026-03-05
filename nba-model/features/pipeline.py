"""
Master Feature Engineering Pipeline
Combines all feature modules into a single feature matrix for model training/prediction.
"""

import pandas as pd
import numpy as np
from loguru import logger
from .team_metrics import TeamMetricsBuilder
from .player_impact import PlayerImpactBuilder
from .form import FormBuilder
from .situational import SituationalBuilder
from .betting_market import BettingMarketBuilder


class FeaturePipeline:
    """
    Orchestrates all feature builders and returns a unified DataFrame.
    Each row = one game half (home team perspective).
    Target: home_margin (positive = home win).
    """

    def __init__(self, db_session):
        self.db = db_session
        self.team_metrics = TeamMetricsBuilder(db_session)
        self.player_impact = PlayerImpactBuilder(db_session)
        self.form = FormBuilder(db_session)
        self.situational = SituationalBuilder(db_session)
        self.market = BettingMarketBuilder(db_session)

    def build_features(self, game_ids: list = None, season: int = None) -> pd.DataFrame:
        """
        Build complete feature matrix for a list of game_ids or an entire season.
        Returns DataFrame with one row per game, features + target.
        """
        logger.info("Building feature matrix...")

        # Base game frame
        games_df = self._load_games(game_ids, season)
        if games_df.empty:
            logger.warning("No games found for feature building")
            return pd.DataFrame()

        # Build each feature group
        features = [
            games_df[["game_id", "game_date", "season", "home_team", "away_team",
                       "home_margin", "playoff"]].copy()
        ]

        logger.info("  Building team metrics...")
        features.append(self.team_metrics.build(games_df))

        logger.info("  Building player impact...")
        features.append(self.player_impact.build(games_df))

        logger.info("  Building form features...")
        features.append(self.form.build(games_df))

        logger.info("  Building situational features...")
        features.append(self.situational.build(games_df))

        logger.info("  Building betting market features...")
        features.append(self.market.build(games_df))

        # Combine
        combined = features[0]
        for df in features[1:]:
            if not df.empty:
                combined = combined.merge(df, on="game_id", how="left")

        logger.info(f"Feature matrix: {combined.shape[0]} games x {combined.shape[1]} features")
        return combined

    def _load_games(self, game_ids, season):
        query = "SELECT * FROM games WHERE is_completed = TRUE"
        params = {}
        if game_ids:
            query += " AND game_id = ANY(:ids)"
            params["ids"] = game_ids
        elif season:
            query += " AND season = :season"
            params["season"] = season
        import pandas as pd
        from sqlalchemy import text
        return pd.read_sql(text(query), self.db.bind, params=params)

    def get_feature_names(self) -> list:
        """Return list of feature column names (exclude target + metadata)."""
        exclude = {"game_id", "game_date", "season", "home_team", "away_team",
                   "home_margin", "playoff"}
        sample = self.build_features(season=2023)
        return [c for c in sample.columns if c not in exclude]

    def build_prediction_features(self, home_team: str, away_team: str,
                                   game_date: str, vegas_spread: float) -> pd.DataFrame:
        """
        Build features for a single upcoming game (no target variable).
        Used for live predictions.
        """
        pseudo_game = pd.DataFrame([{
            "game_id": f"PRED_{home_team}_{away_team}_{game_date}",
            "game_date": game_date,
            "season": int(game_date[:4]),
            "home_team": home_team,
            "away_team": away_team,
            "home_margin": None,
            "playoff": False,
            "vegas_spread": vegas_spread,
        }])

        features = [pseudo_game]
        features.append(self.team_metrics.build(pseudo_game))
        features.append(self.player_impact.build(pseudo_game))
        features.append(self.form.build(pseudo_game))
        features.append(self.situational.build(pseudo_game))
        features.append(self.market.build(pseudo_game, live=True))

        combined = features[0]
        for df in features[1:]:
            if not df.empty:
                combined = combined.merge(df, on="game_id", how="left")

        return combined
