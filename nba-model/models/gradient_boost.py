"""
Gradient Boosting Model (XGBoost + LightGBM)
Predicts home team margin of victory.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
import optuna
import joblib
import os
from loguru import logger


class GradientBoostModel:
    """
    Dual XGBoost + LightGBM stack. Each model predicts home margin.
    Final output = weighted average of both.
    """

    def __init__(self, model_dir: str = "models/saved"):
        self.model_dir = model_dir
        self.xgb_model = None
        self.lgb_model = None
        self.feature_names = []
        self.xgb_weight = 0.5
        self.lgb_weight = 0.5

    def fit(self, X: pd.DataFrame, y: pd.Series, optimize: bool = True):
        """Train both models. Optionally run Optuna hyperparameter search."""
        self.feature_names = X.columns.tolist()

        # Fill missing values
        X_clean = X.fillna(X.median())

        if optimize:
            logger.info("Running XGBoost hyperparameter search...")
            xgb_params = self._optimize_xgb(X_clean, y)
            logger.info("Running LightGBM hyperparameter search...")
            lgb_params = self._optimize_lgb(X_clean, y)
        else:
            xgb_params = self._default_xgb_params()
            lgb_params = self._default_lgb_params()

        logger.info("Training XGBoost...")
        self.xgb_model = xgb.XGBRegressor(**xgb_params, random_state=42)
        self.xgb_model.fit(X_clean, y, eval_set=[(X_clean, y)], verbose=False)

        logger.info("Training LightGBM...")
        self.lgb_model = lgb.LGBMRegressor(**lgb_params, random_state=42, verbose=-1)
        self.lgb_model.fit(X_clean, y)

        # Weight by validation MAE
        xgb_preds = self.xgb_model.predict(X_clean)
        lgb_preds = self.lgb_model.predict(X_clean)
        xgb_mae = mean_absolute_error(y, xgb_preds)
        lgb_mae = mean_absolute_error(y, lgb_preds)
        total_inv = 1/xgb_mae + 1/lgb_mae
        self.xgb_weight = (1/xgb_mae) / total_inv
        self.lgb_weight = (1/lgb_mae) / total_inv
        logger.info(f"GBM weights — XGB: {self.xgb_weight:.2f}, LGB: {self.lgb_weight:.2f}")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_clean = X[self.feature_names].fillna(X[self.feature_names].median())
        xgb_pred = self.xgb_model.predict(X_clean)
        lgb_pred = self.lgb_model.predict(X_clean)
        return self.xgb_weight * xgb_pred + self.lgb_weight * lgb_pred

    def get_feature_importance(self) -> pd.DataFrame:
        xgb_imp = pd.Series(
            self.xgb_model.feature_importances_,
            index=self.feature_names,
            name="xgb_importance"
        )
        lgb_imp = pd.Series(
            self.lgb_model.feature_importances_,
            index=self.feature_names,
            name="lgb_importance"
        )
        df = pd.concat([xgb_imp, lgb_imp], axis=1)
        df["combined"] = self.xgb_weight * df["xgb_importance"] + self.lgb_weight * df["lgb_importance"]
        return df.sort_values("combined", ascending=False)

    def save(self, path: str = None):
        path = path or os.path.join(self.model_dir, "gradient_boost.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            "xgb": self.xgb_model,
            "lgb": self.lgb_model,
            "features": self.feature_names,
            "weights": (self.xgb_weight, self.lgb_weight),
        }, path)
        logger.info(f"GBM model saved to {path}")

    def load(self, path: str = None):
        path = path or os.path.join(self.model_dir, "gradient_boost.pkl")
        data = joblib.load(path)
        self.xgb_model = data["xgb"]
        self.lgb_model = data["lgb"]
        self.feature_names = data["features"]
        self.xgb_weight, self.lgb_weight = data["weights"]
        logger.info(f"GBM model loaded from {path}")

    def _optimize_xgb(self, X, y, n_trials=50) -> dict:
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
                "tree_method": "hist",
            }
            tscv = TimeSeriesSplit(n_splits=5)
            maes = []
            for train_idx, val_idx in tscv.split(X):
                m = xgb.XGBRegressor(**params, random_state=42)
                m.fit(X.iloc[train_idx], y.iloc[train_idx], verbose=False)
                preds = m.predict(X.iloc[val_idx])
                maes.append(mean_absolute_error(y.iloc[val_idx], preds))
            return np.mean(maes)

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        return {**study.best_params, "tree_method": "hist"}

    def _optimize_lgb(self, X, y, n_trials=50) -> dict:
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10, log=True),
                "verbose": -1,
            }
            tscv = TimeSeriesSplit(n_splits=5)
            maes = []
            for train_idx, val_idx in tscv.split(X):
                m = lgb.LGBMRegressor(**params, random_state=42)
                m.fit(X.iloc[train_idx], y.iloc[train_idx])
                preds = m.predict(X.iloc[val_idx])
                maes.append(mean_absolute_error(y.iloc[val_idx], preds))
            return np.mean(maes)

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        return {**study.best_params, "verbose": -1}

    def _default_xgb_params(self) -> dict:
        return {
            "n_estimators": 500, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_weight": 3, "reg_alpha": 0.1, "reg_lambda": 1.0,
            "tree_method": "hist",
        }

    def _default_lgb_params(self) -> dict:
        return {
            "n_estimators": 500, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_samples": 20, "reg_alpha": 0.1, "reg_lambda": 1.0,
            "verbose": -1,
        }
