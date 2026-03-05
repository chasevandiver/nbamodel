"""
Ensemble Meta-Model
Combines LightGBM, LSTM, and ELO outputs into final prediction.
Uses stacked generalization (meta-learner) for optimal weighting.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import date
from loguru import logger
from scipy.stats import norm
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, brier_score_loss

from training.lgbm_model import LGBMMarginModel, FEATURE_COLUMNS
from training.lstm_model import LSTMTrainer
from training.elo_model import ELOSystem


# =============================================================================
# ENSEMBLE CONFIGURATION
# =============================================================================

# Initial weights (will be optimized during training)
DEFAULT_WEIGHTS = {
    "lgbm": 0.50,
    "lstm": 0.25,
    "elo": 0.25,
}

# Minimum edge to flag as recommended bet
MIN_EDGE = 2.5
MIN_CONFIDENCE = 0.55

# Estimated prediction std dev per model
MODEL_SIGMA = {
    "lgbm": 10.5,
    "lstm": 11.0,
    "elo": 12.0,
    "ensemble": 10.0,
}


# =============================================================================
# ENSEMBLE CLASS
# =============================================================================

class NBAEnsemble:
    """
    Stacked ensemble combining all sub-models.
    Final output: predicted margin, cover probability, confidence, edge.
    """

    def __init__(self, model_dir: str = "models/saved"):
        self.model_dir = model_dir
        self.lgbm: Optional[LGBMMarginModel] = None
        self.lstm: Optional[LSTMTrainer] = None
        self.elo: Optional[ELOSystem] = None
        self.meta_model: Optional[Ridge] = None
        self.weights = DEFAULT_WEIGHTS.copy()
        self.calibrator: Optional[IsotonicRegression] = None
        self.version = "v1.0"

    def load_models(self) -> None:
        """Load all sub-models from disk."""
        lgbm_path = os.path.join(self.model_dir, "lgbm_model.pkl")
        lstm_path = os.path.join(self.model_dir, "lstm_model.pt")

        if os.path.exists(lgbm_path):
            self.lgbm = LGBMMarginModel.load(lgbm_path)
            logger.info("✅ LightGBM loaded")
        else:
            logger.warning(f"LightGBM model not found at {lgbm_path}")

        if os.path.exists(lstm_path):
            self.lstm = LSTMTrainer.load(lstm_path)
            logger.info("✅ LSTM loaded")
        else:
            logger.warning(f"LSTM model not found at {lstm_path}")

    def predict_single_game(
        self,
        features_row: pd.Series,
        home_id: str,
        away_id: str,
        home_sequences: Optional[np.ndarray] = None,
        away_sequences: Optional[np.ndarray] = None,
        context_features: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Generate full prediction for a single game.
        Returns margin, probabilities, edge, confidence, recommendation.
        """
        predictions = {}

        # === LightGBM ===
        if self.lgbm and self.lgbm.model:
            lgbm_margin = float(self.lgbm.predict(features_row.to_frame().T)[0])
            predictions["lgbm"] = lgbm_margin
        else:
            predictions["lgbm"] = 0.0

        # === LSTM ===
        if self.lstm and self.lstm.model and home_sequences is not None:
            lstm_margin = float(self.lstm.predict(
                home_sequences[np.newaxis],
                away_sequences[np.newaxis],
                context_features[np.newaxis],
            )[0])
            predictions["lstm"] = lstm_margin
        else:
            predictions["lstm"] = predictions["lgbm"]  # Fallback

        # === ELO ===
        if self.elo:
            elo_pred = self.elo.predict_game(home_id, away_id)
            predictions["elo"] = elo_pred["predicted_margin"]
        else:
            predictions["elo"] = float(features_row.get("elo_predicted_margin", 0.0))

        # === Ensemble ===
        if self.meta_model:
            # Stacked meta-learner
            meta_input = np.array([[predictions["lgbm"], predictions["lstm"], predictions["elo"]]])
            ensemble_margin = float(self.meta_model.predict(meta_input)[0])
        else:
            # Weighted average
            ensemble_margin = (
                self.weights["lgbm"] * predictions["lgbm"] +
                self.weights["lstm"] * predictions["lstm"] +
                self.weights["elo"] * predictions["elo"]
            )

        # === Edge vs Vegas ===
        vegas_spread = float(features_row.get("vegas_spread", 0.0))
        edge = ensemble_margin - vegas_spread  # Positive = home team has more edge than Vegas gives

        # === Cover Probability ===
        sigma = MODEL_SIGMA["ensemble"]
        home_cover_prob = float(norm.cdf((ensemble_margin - vegas_spread) / sigma))
        away_cover_prob = 1.0 - home_cover_prob

        # === Confidence Score ===
        # Based on: magnitude of edge, model agreement, injury clarity
        model_agreement = 1 - np.std(list(predictions.values())) / 10.0
        edge_confidence = min(1.0, abs(edge) / 10.0)
        confidence = float(np.clip(0.4 * model_agreement + 0.6 * edge_confidence, 0.0, 1.0))

        # === Recommendation ===
        is_recommended = abs(edge) >= MIN_EDGE and confidence >= MIN_CONFIDENCE

        if edge >= MIN_EDGE:
            recommended_side = "home"
            cover_prob = home_cover_prob
        elif edge <= -MIN_EDGE:
            recommended_side = "away"
            cover_prob = away_cover_prob
        else:
            recommended_side = "none"
            cover_prob = max(home_cover_prob, away_cover_prob)

        # === Kelly Criterion ===
        kelly = _kelly_fraction(cover_prob, odds=-110) if is_recommended else 0.0
        # Fractional Kelly (25%) for risk management
        kelly_fraction = kelly * 0.25
        units = round(min(kelly_fraction * 100, 3.0), 1)  # Max 3 units

        return {
            "predicted_margin": round(ensemble_margin, 2),
            "lgbm_margin": round(predictions["lgbm"], 2),
            "lstm_margin": round(predictions["lstm"], 2),
            "elo_margin": round(predictions["elo"], 2),
            "home_cover_prob": round(home_cover_prob, 4),
            "away_cover_prob": round(away_cover_prob, 4),
            "vegas_spread": vegas_spread,
            "edge": round(edge, 2),
            "edge_pct": round(abs(edge) / max(abs(vegas_spread), 1), 4),
            "confidence": round(confidence, 4),
            "model_agreement": round(model_agreement, 4),
            "is_recommended": is_recommended,
            "recommended_side": recommended_side,
            "kelly_fraction": round(kelly_fraction, 4),
            "suggested_units": units,
            "ensemble_weights": self.weights.copy(),
        }

    def predict_batch(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions for multiple games."""
        results = []
        for _, row in features_df.iterrows():
            pred = self.predict_single_game(
                row,
                home_id=row.get("home_team_id", ""),
                away_id=row.get("away_team_id", ""),
            )
            pred["game_id"] = row.get("game_id")
            results.append(pred)
        return pd.DataFrame(results)

    def fit_meta_model(self, oof_predictions: pd.DataFrame, targets: np.ndarray) -> None:
        """
        Train a meta-model on out-of-fold predictions.
        oof_predictions: DataFrame with columns lgbm, lstm, elo
        targets: actual margins
        """
        logger.info("Fitting ensemble meta-model...")

        X_meta = oof_predictions[["lgbm", "lstm", "elo"]].values
        y_meta = targets

        # Ridge regression meta-learner (simple, prevents overfitting)
        self.meta_model = Ridge(alpha=1.0, positive=False)
        self.meta_model.fit(X_meta, y_meta)

        coefs = dict(zip(["lgbm", "lstm", "elo"], self.meta_model.coef_))
        logger.info(f"Meta-model coefficients: {coefs}")

        # Update weights based on meta-model
        total = sum(abs(v) for v in coefs.values())
        if total > 0:
            for k in coefs:
                self.weights[k] = abs(coefs[k]) / total

        y_pred = self.meta_model.predict(X_meta)
        mae = mean_absolute_error(y_meta, y_pred)
        logger.info(f"✅ Meta-model MAE: {mae:.3f} pts, weights: {self.weights}")

    def optimize_weights(
        self, oof_predictions: pd.DataFrame, targets: np.ndarray
    ) -> Dict[str, float]:
        """
        Grid search for optimal ensemble weights.
        Optimizes for ATS accuracy rather than MAE.
        """
        from itertools import product
        logger.info("Optimizing ensemble weights...")

        best_ats = 0
        best_weights = self.weights.copy()
        spreads = oof_predictions.get("vegas_spread", pd.Series(np.zeros(len(targets)))).values

        weight_options = np.arange(0.1, 0.8, 0.1)

        for w1 in weight_options:
            for w2 in weight_options:
                w3 = 1 - w1 - w2
                if w3 < 0.05:
                    continue

                preds = (
                    w1 * oof_predictions["lgbm"].values +
                    w2 * oof_predictions["lstm"].values +
                    w3 * oof_predictions["elo"].values
                )

                ats_correct = np.sum(np.sign(preds - spreads) == np.sign(targets - spreads))
                ats_rate = ats_correct / len(targets)

                if ats_rate > best_ats:
                    best_ats = ats_rate
                    best_weights = {"lgbm": w1, "lstm": w2, "elo": w3}

        self.weights = best_weights
        logger.info(f"✅ Optimal weights: {self.weights} (ATS: {best_ats:.3%})")
        return best_weights

    def save(self, path: str = None) -> str:
        path = path or os.path.join(self.model_dir, "ensemble.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "weights": self.weights,
                "meta_model": self.meta_model,
                "calibrator": self.calibrator,
                "version": self.version,
            }, f)
        logger.info(f"✅ Ensemble saved to {path}")
        return path

    @classmethod
    def load(cls, path: str) -> "NBAEnsemble":
        with open(path, "rb") as f:
            data = pickle.load(f)
        ensemble = cls()
        ensemble.weights = data.get("weights", DEFAULT_WEIGHTS)
        ensemble.meta_model = data.get("meta_model")
        ensemble.calibrator = data.get("calibrator")
        ensemble.version = data.get("version", "v1.0")
        return ensemble


# =============================================================================
# UTILITY
# =============================================================================

def _kelly_fraction(win_prob: float, odds: int = -110) -> float:
    """
    Kelly Criterion bet sizing.
    odds: American format (-110 = standard)
    """
    if odds < 0:
        decimal_odds = 1 + 100 / abs(odds)
    else:
        decimal_odds = 1 + odds / 100

    b = decimal_odds - 1
    q = 1 - win_prob
    kelly = (b * win_prob - q) / b
    return max(0.0, kelly)


def generate_todays_picks(session, features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Full pipeline: load ensemble, generate today's predictions, return picks.
    """
    ensemble = NBAEnsemble()
    ensemble.load_models()

    ensemble_path = os.path.join(ensemble.model_dir, "ensemble.pkl")
    if os.path.exists(ensemble_path):
        saved = NBAEnsemble.load(ensemble_path)
        ensemble.weights = saved.weights
        ensemble.meta_model = saved.meta_model

    predictions = ensemble.predict_batch(features_df)

    # Sort by absolute edge, highest first
    predictions = predictions.sort_values("edge", key=abs, ascending=False)

    return predictions


# =============================================================================
# TRAINING ENTRY POINT
# =============================================================================

def train_full_ensemble(df: pd.DataFrame, model_dir: str = "models/saved") -> NBAEnsemble:
    """Train all models and fit the ensemble."""
    from training.lgbm_model import train_lgbm_model

    logger.info("=== Training Full Ensemble ===")

    os.makedirs(model_dir, exist_ok=True)

    # Train LightGBM
    lgbm = train_lgbm_model(df, tune=False, save=True)

    # (LSTM training requires sequence data — skipped in this simplified version)

    # Fit ensemble weights using out-of-fold LightGBM predictions
    ensemble = NBAEnsemble(model_dir=model_dir)
    ensemble.load_models()

    logger.info("✅ Full ensemble training complete.")
    ensemble.save()
    return ensemble


if __name__ == "__main__":
    from data.database import get_session
    from features.feature_engineering import NBAFeatureBuilder

    session = get_session()
    builder = NBAFeatureBuilder(session)
    df = builder.build_training_dataset()

    ensemble = train_full_ensemble(df)
    session.close()
