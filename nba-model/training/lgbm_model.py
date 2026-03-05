"""
LightGBM Gradient Boosting Model
Primary tabular ML model for NBA ATS prediction.
Predicts: margin of victory, cover probability
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from datetime import date
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, brier_score_loss
import optuna
from loguru import logger


# =============================================================================
# FEATURE COLUMNS
# =============================================================================

# All features used by the model (order matters for SHAP explanations)
FEATURE_COLUMNS = [
    # Rolling efficiency — home
    "home_off_rtg_l3", "home_off_rtg_l5", "home_off_rtg_l10",
    "home_def_rtg_l3", "home_def_rtg_l5", "home_def_rtg_l10",
    "home_net_rtg_l3", "home_net_rtg_l5", "home_net_rtg_l10",
    "home_margin_l3", "home_margin_l5", "home_margin_l10",
    "home_efg_l5", "home_efg_l10",
    "home_ts_l5", "home_ts_l10",
    "home_tov_l5", "home_tov_l10",
    "home_oreb_l5", "home_oreb_l10",
    "home_pace_l5", "home_pace_l10",
    # Rolling efficiency — away
    "away_off_rtg_l3", "away_off_rtg_l5", "away_off_rtg_l10",
    "away_def_rtg_l3", "away_def_rtg_l5", "away_def_rtg_l10",
    "away_net_rtg_l3", "away_net_rtg_l5", "away_net_rtg_l10",
    "away_margin_l3", "away_margin_l5", "away_margin_l10",
    "away_efg_l5", "away_efg_l10",
    "away_ts_l5", "away_ts_l10",
    "away_tov_l5", "away_tov_l10",
    "away_oreb_l5", "away_oreb_l10",
    "away_pace_l5", "away_pace_l10",
    # Differentials
    "net_rtg_diff_l5", "net_rtg_diff_l10",
    "off_rtg_diff_l5", "off_rtg_diff_l10",
    "def_rtg_diff_l5", "def_rtg_diff_l10",
    "margin_diff_l5", "margin_diff_l10",
    "efg_diff_l5", "efg_diff_l10",
    # Matchup adjusted
    "home_adj_off_rtg", "away_adj_off_rtg",
    "home_avg_opp_def_rtg", "away_avg_opp_def_rtg",
    "projected_home_off_rtg", "projected_away_off_rtg", "projected_pace",
    # ELO
    "home_elo", "away_elo", "elo_diff", "elo_predicted_margin",
    "home_elo_off", "home_elo_def", "away_elo_off", "away_elo_def",
    # Situational
    "home_rest_days", "away_rest_days", "rest_diff",
    "home_b2b", "away_b2b", "b2b_diff",
    "home_court_advantage",
    "away_travel_miles", "home_travel_miles",
    "altitude_factor",
    "is_playoff",
    "home_revenge", "away_revenge",
    "day_of_week", "month", "season_stage",
    # Injuries
    "home_injury_pts_lost", "away_injury_pts_lost",
    "home_injury_count_out", "away_injury_count_out",
    "home_injury_star_out", "away_injury_star_out",
    "injury_pts_diff",
    # Market
    "vegas_spread", "vegas_total",
    "line_movement", "public_pct_home",
    "sharp_pct_home", "reverse_line_movement", "steam_move",
    # Season metrics
    "home_season_off_rtg", "home_season_def_rtg", "home_season_net_rtg",
    "away_season_off_rtg", "away_season_def_rtg", "away_season_net_rtg",
    "home_win_pct", "away_win_pct", "home_games_played",
    "season_net_rtg_diff", "win_pct_diff",
    # ATS history
    "home_ats_win_rate_l20", "away_ats_win_rate_l20",
    "home_avg_cover_margin_l20", "away_avg_cover_margin_l20",
    "home_ats_home_rate", "home_ats_away_rate",
    "away_ats_home_rate", "away_ats_away_rate",
    # Pythagorean
    "home_pyth_win_pct", "away_pyth_win_pct",
    "home_luck_factor", "away_luck_factor",
    "home_pts_per_game", "away_pts_per_game",
    "pyth_win_pct_diff",
]

TARGET_MARGIN = "target_margin"

# Default hyperparameters (tuned via Optuna)
DEFAULT_LGBM_PARAMS = {
    "objective": "regression",
    "metric": ["mae", "rmse"],
    "boosting_type": "gbdt",
    "num_leaves": 63,
    "max_depth": 8,
    "learning_rate": 0.05,
    "n_estimators": 800,
    "min_child_samples": 30,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 0.2,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


# =============================================================================
# MODEL CLASS
# =============================================================================

class LGBMMarginModel:
    """
    LightGBM model that predicts margin of victory.
    Uses walk-forward cross-validation with time series splits.
    """

    def __init__(self, params: Dict = None, model_dir: str = "models/saved"):
        self.params = params or DEFAULT_LGBM_PARAMS
        self.model_dir = model_dir
        self.model: Optional[lgb.LGBMRegressor] = None
        self.scaler = StandardScaler()
        self.feature_importances: Optional[pd.DataFrame] = None
        self.val_metrics: Dict = {}

    def prepare_features(self, df: pd.DataFrame, fit_scaler: bool = False) -> pd.DataFrame:
        """Extract and clean feature matrix."""
        # Fill missing features with 0 (conservative fallback)
        feature_df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0.0)

        # Clip outliers at 3 std (prevent extreme values from corrupting)
        for col in feature_df.columns:
            if feature_df[col].dtype in [np.float64, np.float32, float]:
                mean = feature_df[col].mean()
                std = feature_df[col].std()
                feature_df[col] = feature_df[col].clip(mean - 3 * std, mean + 3 * std)

        return feature_df

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        use_early_stopping: bool = True,
    ) -> None:
        """Train the LightGBM margin model."""
        logger.info("Training LightGBM margin model...")

        X_train = self.prepare_features(train_df, fit_scaler=True)
        y_train = train_df[TARGET_MARGIN].values

        # Remove rows with missing targets
        valid_mask = ~np.isnan(y_train)
        X_train = X_train[valid_mask]
        y_train = y_train[valid_mask]

        callbacks = []
        eval_set = None

        if val_df is not None and use_early_stopping:
            X_val = self.prepare_features(val_df)
            y_val = val_df[TARGET_MARGIN].values
            val_mask = ~np.isnan(y_val)
            X_val = X_val[val_mask]
            y_val = y_val[val_mask]

            eval_set = [(X_val, y_val)]
            callbacks = [lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)]

        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            callbacks=callbacks if callbacks else None,
        )

        # Feature importance
        self.feature_importances = pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "importance_gain": self.model.booster_.feature_importance(importance_type="gain"),
            "importance_split": self.model.booster_.feature_importance(importance_type="split"),
        }).sort_values("importance_gain", ascending=False)

        # Validation metrics
        if val_df is not None:
            y_pred = self.model.predict(X_val)
            self.val_metrics = {
                "mae": float(mean_absolute_error(y_val, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_val, y_pred))),
                "n_val": len(y_val),
            }
            logger.info(f"  Validation MAE: {self.val_metrics['mae']:.3f} pts")
            logger.info(f"  Validation RMSE: {self.val_metrics['rmse']:.3f} pts")

        train_mae = mean_absolute_error(y_train, self.model.predict(X_train))
        logger.info(f"  Train MAE: {train_mae:.3f} pts")
        logger.info(f"✅ LightGBM training complete. Best iteration: {self.model.best_iteration_}")

    def walk_forward_cv(self, df: pd.DataFrame, n_splits: int = 5) -> Dict:
        """
        Walk-forward time-series cross-validation.
        Trains on past, validates on future — prevents data leakage.
        """
        logger.info(f"Walk-forward CV with {n_splits} splits...")

        df = df.sort_values("game_date").copy()
        df = df.dropna(subset=[TARGET_MARGIN])

        tscv = TimeSeriesSplit(n_splits=n_splits)
        X = self.prepare_features(df)
        y = df[TARGET_MARGIN].values

        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = lgb.LGBMRegressor(**self.params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                     callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])

            y_pred = model.predict(X_val)
            mae = mean_absolute_error(y_val, y_pred)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))

            # ATS accuracy (with 0 spread as baseline)
            if "vegas_spread" in df.columns:
                spreads = df.iloc[val_idx]["vegas_spread"].values
                ats_correct = np.sum(
                    np.sign(y_pred - spreads) == np.sign(y_val - spreads)
                )
                ats_rate = ats_correct / len(y_val)
            else:
                ats_rate = None

            fold_metrics.append({
                "fold": fold + 1,
                "n_train": len(y_train),
                "n_val": len(y_val),
                "mae": mae,
                "rmse": rmse,
                "ats_rate": ats_rate,
            })
            logger.info(f"  Fold {fold+1}: MAE={mae:.3f}, RMSE={rmse:.3f}, ATS={ats_rate:.3%}" if ats_rate else f"  Fold {fold+1}: MAE={mae:.3f}, RMSE={rmse:.3f}")

        mean_mae = np.mean([m["mae"] for m in fold_metrics])
        mean_ats = np.mean([m["ats_rate"] for m in fold_metrics if m["ats_rate"]])

        logger.info(f"CV Summary: MAE={mean_mae:.3f} pts, ATS={mean_ats:.3%}")
        return {"fold_metrics": fold_metrics, "mean_mae": mean_mae, "mean_ats": mean_ats}

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict margin of victory."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        X = self.prepare_features(df)
        return self.model.predict(X)

    def predict_cover_prob(self, df: pd.DataFrame, spread_col: str = "vegas_spread") -> np.ndarray:
        """
        Estimate probability of covering spread.
        Uses a Gaussian distribution around predicted margin.
        """
        predicted_margins = self.predict(df)
        spreads = df[spread_col].values

        # Estimated prediction error std dev (~10-11 pts for NBA)
        sigma = 11.0

        # P(margin > spread) = normal CDF
        from scipy.stats import norm
        probs = norm.cdf((predicted_margins - spreads) / sigma)

        return probs

    def tune_hyperparameters(self, df: pd.DataFrame, n_trials: int = 50) -> Dict:
        """Use Optuna for hyperparameter optimization."""
        logger.info(f"Tuning hyperparameters ({n_trials} trials)...")

        df = df.dropna(subset=[TARGET_MARGIN]).sort_values("game_date")
        X = self.prepare_features(df)
        y = df[TARGET_MARGIN].values
        dates = df["game_date"].values

        # Use last 20% as validation
        split = int(len(df) * 0.8)
        X_train, X_val = X.iloc[:split], X.iloc[split:]
        y_train, y_val = y[:split], y[split:]

        def objective(trial):
            params = {
                "objective": "regression",
                "metric": "mae",
                "boosting_type": "gbdt",
                "num_leaves": trial.suggest_int("num_leaves", 20, 100),
                "max_depth": trial.suggest_int("max_depth", 4, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 200, 1200),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
                "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 0.5),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 0.5),
                "verbose": -1,
                "n_jobs": -1,
            }
            model = lgb.LGBMRegressor(**params)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            return mean_absolute_error(y_val, y_pred)

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        best_params = {**DEFAULT_LGBM_PARAMS, **study.best_params}
        logger.info(f"✅ Best MAE: {study.best_value:.3f} pts")
        logger.info(f"Best params: {study.best_params}")

        self.params = best_params
        return best_params

    def save(self, path: str = None) -> str:
        """Save model to disk."""
        if path is None:
            path = os.path.join(self.model_dir, "lgbm_model.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)

        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "scaler": self.scaler,
                "params": self.params,
                "feature_importances": self.feature_importances,
                "val_metrics": self.val_metrics,
            }, f)

        logger.info(f"✅ LightGBM model saved to {path}")
        return path

    @classmethod
    def load(cls, path: str) -> "LGBMMarginModel":
        """Load model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        instance = cls()
        instance.model = data["model"]
        instance.scaler = data["scaler"]
        instance.params = data["params"]
        instance.feature_importances = data.get("feature_importances")
        instance.val_metrics = data.get("val_metrics", {})
        logger.info(f"✅ LightGBM model loaded from {path}")
        return instance

    def get_feature_importance_report(self, top_n: int = 30) -> pd.DataFrame:
        """Return top N most important features."""
        if self.feature_importances is None:
            return pd.DataFrame()
        return self.feature_importances.head(top_n)


# =============================================================================
# TRAINING SCRIPT
# =============================================================================

def train_lgbm_model(df: pd.DataFrame, tune: bool = False, save: bool = True) -> LGBMMarginModel:
    """Full training pipeline for LightGBM."""
    logger.info("=== Training LightGBM Model ===")

    df = df.dropna(subset=[TARGET_MARGIN]).sort_values("game_date")

    # Split: last season as holdout test
    seasons = sorted(df["game_date"].apply(lambda d: d.year).unique())
    test_year = seasons[-1]

    train_df = df[df["game_date"].apply(lambda d: d.year) < test_year]
    test_df = df[df["game_date"].apply(lambda d: d.year) >= test_year]

    # Further split train into train/val (last 15% of train)
    split = int(len(train_df) * 0.85)
    val_df = train_df.iloc[split:]
    train_df = train_df.iloc[:split]

    logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    model = LGBMMarginModel()

    if tune:
        model.tune_hyperparameters(train_df, n_trials=50)

    model.train(train_df, val_df=val_df)

    # Walk-forward CV
    model.walk_forward_cv(df[df["game_date"].apply(lambda d: d.year) < test_year], n_splits=5)

    # Final test set evaluation
    X_test = model.prepare_features(test_df)
    y_test = test_df[TARGET_MARGIN].values
    y_pred = model.predict(test_df)
    test_mae = mean_absolute_error(y_test, y_pred)
    logger.info(f"🎯 Test set MAE: {test_mae:.3f} pts")

    if "vegas_spread" in test_df.columns:
        spreads = test_df["vegas_spread"].values
        ats_correct = np.sum(np.sign(y_pred - spreads) == np.sign(y_test - spreads))
        ats_rate = ats_correct / len(y_test)
        logger.info(f"🎯 Test ATS: {ats_rate:.3%} ({ats_correct}/{len(y_test)})")

    if save:
        model.save()

    return model


if __name__ == "__main__":
    from data.database import get_session
    from features.feature_engineering import NBAFeatureBuilder

    session = get_session()
    builder = NBAFeatureBuilder(session)
    df = builder.build_training_dataset()
    df.to_parquet("data/processed/training_features.parquet", index=False)

    model = train_lgbm_model(df, tune=False, save=True)
    print(model.get_feature_importance_report(20))
    session.close()
