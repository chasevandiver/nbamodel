"""
Backtesting Engine
Evaluates model performance across historical seasons with proper time-series separation.
No look-ahead bias: models are trained on past data, evaluated on future data.
"""

import pandas as pd
import numpy as np
from loguru import logger
from scipy.stats import norm
from .metrics import BacktestMetrics


class BacktestEngine:
    """
    Walk-forward backtesting for NBA ATS models.
    Trains on seasons 1..N, tests on season N+1, rolling forward.
    """

    def __init__(self, pipeline, gbm_class, lstm_class, elo_class, ensemble_class,
                 model_dir: str = "models/backtest"):
        self.pipeline = pipeline
        self.GBM = gbm_class
        self.LSTM = lstm_class
        self.ELO = elo_class
        self.Ensemble = ensemble_class
        self.model_dir = model_dir
        self.results = []

    def run(self, seasons: list, train_window: int = 4,
            skip_lstm: bool = False) -> pd.DataFrame:
        """
        Walk-forward test.
        seasons: list of season years, e.g. [2014, 2015, ..., 2023]
        train_window: how many seasons to train on
        """
        logger.info(f"Starting backtest: {min(seasons)}–{max(seasons)}, "
                    f"train_window={train_window}")

        test_seasons = seasons[train_window:]
        all_predictions = []

        for test_season in test_seasons:
            train_seasons = [s for s in seasons if s < test_season][-train_window:]
            logger.info(f"  Test: {test_season} | Train: {train_seasons}")

            # Build training data
            train_data = self._build_data(train_seasons)
            test_data = self._build_data([test_season])

            if train_data.empty or test_data.empty:
                logger.warning(f"    Skipping {test_season}: insufficient data")
                continue

            # Train models
            models = self._train_models(train_data, skip_lstm=skip_lstm)

            # Generate predictions for test season
            season_preds = self._predict(models, test_data)
            season_preds["test_season"] = test_season
            all_predictions.append(season_preds)

            # Season metrics
            metrics = BacktestMetrics.compute(season_preds)
            logger.info(f"    ATS: {metrics['ats_record']} "
                        f"({metrics['ats_win_rate']:.1%}) | "
                        f"ROI: {metrics['roi']:.2%} | "
                        f"Bets: {metrics['total_bets']}")

        if not all_predictions:
            return pd.DataFrame()

        full_results = pd.concat(all_predictions, ignore_index=True)
        self.results = full_results

        # Full backtest summary
        logger.info("\n=== BACKTEST SUMMARY ===")
        summary = BacktestMetrics.compute(full_results)
        BacktestMetrics.print_summary(summary)

        return full_results

    def _build_data(self, seasons: list) -> pd.DataFrame:
        all_data = []
        for season in seasons:
            df = self.pipeline.build_features(season=season)
            if not df.empty:
                all_data.append(df)
        return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

    def _train_models(self, train_data: pd.DataFrame, skip_lstm: bool = False) -> dict:
        feature_cols = self.pipeline.get_feature_names()
        X_train = train_data[feature_cols]
        y_train = train_data["home_margin"]

        # ELO
        elo = self.ELO()
        elo.fit_historical(train_data[["game_date","home_team","away_team",
                                        "home_score","away_score","season"]].dropna())

        # GBM
        gbm = self.GBM(model_dir=self.model_dir)
        gbm.fit(X_train, y_train, optimize=False)

        # LSTM (optional)
        lstm = None
        if not skip_lstm:
            from sqlalchemy import text
            try:
                team_stats = pd.read_sql(text("..."), self.pipeline.db.bind)
                lstm = self.LSTM(model_dir=self.model_dir)
                home_s, away_s, targets_s = lstm.build_sequences(train_data, team_stats)
                lstm.fit(home_s, away_s, targets_s)
            except Exception as e:
                logger.warning(f"LSTM training failed: {e}")

        # ELO features for ensemble training
        elo_features = elo.add_elo_features(train_data)
        train_data = train_data.merge(elo_features, on="game_id", how="left")

        # Ensemble
        ensemble_input = pd.DataFrame({
            "gbm_margin": gbm.predict(X_train),
            "lstm_margin": gbm.predict(X_train) * 0.9 if lstm is None else np.zeros(len(train_data)),
            "elo_margin": train_data.get("elo_predicted_margin", pd.Series(np.zeros(len(train_data)))),
        })
        ensemble = self.Ensemble(model_dir=self.model_dir)
        ensemble.fit(ensemble_input, y_train)

        return {"gbm": gbm, "lstm": lstm, "elo": elo, "ensemble": ensemble,
                "feature_cols": feature_cols}

    def _predict(self, models: dict, test_data: pd.DataFrame) -> pd.DataFrame:
        X_test = test_data[models["feature_cols"]]

        gbm_preds = models["gbm"].predict(X_test)
        elo_features = models["elo"].add_elo_features(test_data)
        elo_preds = elo_features["elo_predicted_margin"].values if not elo_features.empty else np.zeros(len(test_data))

        lstm_preds = gbm_preds * 0.9  # Fallback if no LSTM
        if models["lstm"] is not None:
            pass  # Would call lstm.predict() here

        ensemble_input = pd.DataFrame({
            "game_id": test_data["game_id"].values,
            "gbm_margin": gbm_preds,
            "lstm_margin": lstm_preds,
            "elo_margin": elo_preds,
            "vegas_spread": test_data.get("close_spread", pd.Series(np.zeros(len(test_data)))).values,
        })

        preds = models["ensemble"].predict_batch(ensemble_input)

        # Merge actuals
        preds = preds.merge(
            test_data[["game_id", "home_margin", "close_spread"]].rename(
                columns={"home_margin": "actual_margin", "close_spread": "actual_spread"}
            ),
            on="game_id", how="left"
        )

        # Grade the bets
        preds["covered"] = (preds["actual_margin"] + preds["actual_spread"].fillna(0)) > 0
        preds["bet_won"] = (
            ((preds["recommended_bet"] == "HOME_COVER") & preds["covered"]) |
            ((preds["recommended_bet"] == "AWAY_COVER") & ~preds["covered"])
        )

        # Closing line value
        preds["clv"] = np.where(
            preds["recommended_bet"] == "HOME_COVER",
            preds["model_spread"] - preds["actual_spread"].fillna(0),
            preds["actual_spread"].fillna(0) - preds["model_spread"],
        )

        return preds
