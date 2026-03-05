"""
Multi-Model Ensemble — NBA ATS Prediction
Combines XGBoost, LightGBM, LSTM, and ELO into a stacked meta-model.
"""
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple
from dataclasses import dataclass, field, asdict
from loguru import logger

import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss

import torch
import torch.nn as nn

MODELS_DIR = Path(__file__).parent / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# OUTPUT DATACLASS
# ─────────────────────────────────────────────

@dataclass
class GamePrediction:
    game_id: str
    home_team: str
    away_team: str
    game_date: str
    
    # Model outputs
    model_spread: float          # Negative = home favored
    home_cover_prob: float       # 0–1
    away_cover_prob: float       # 0–1
    
    # Vegas
    vegas_spread: float
    edge: float                  # model_spread - vegas_spread
    
    # Confidence
    confidence: float            # 0–1, ensemble agreement
    bet_flag: bool               # True if |edge| >= threshold
    suggested_bet: str           # "HOME -4.5", "AWAY +4.5", or "NO BET"
    
    # Component model outputs
    xgb_spread: float = 0.0
    lgb_spread: float = 0.0
    lstm_spread: float = 0.0
    elo_spread: float = 0.0
    
    def to_dict(self):
        return asdict(self)


# ─────────────────────────────────────────────
# LSTM MODEL
# ─────────────────────────────────────────────

class TeamFormLSTM(nn.Module):
    """LSTM for capturing team momentum from recent game sequences."""
    
    def __init__(self, input_size: int = 12, hidden_size: int = 64, 
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),  # Outputs predicted margin component
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, input_size)
        out, (h_n, _) = self.lstm(x)
        out = self.dropout(h_n[-1])  # Last layer hidden state
        return self.fc(out).squeeze(-1)


class LSTMWrapper:
    """Sklearn-style wrapper for the LSTM."""
    
    def __init__(self, input_size: int = 12, seq_len: int = 10,
                 hidden_size: int = 64, num_layers: int = 2,
                 epochs: int = 50, lr: float = 1e-3):
        self.input_size = input_size
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.lr = lr
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.scaler = StandardScaler()
    
    def _build_sequences(self, X: np.ndarray) -> np.ndarray:
        """Build fixed-length sequences from feature matrix."""
        sequences = []
        for i in range(len(X)):
            start = max(0, i - self.seq_len)
            seq = X[start:i+1]
            # Pad if needed
            if len(seq) < self.seq_len:
                pad = np.zeros((self.seq_len - len(seq), self.input_size))
                seq = np.vstack([pad, seq])
            sequences.append(seq)
        return np.array(sequences)
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        X_scaled = self.scaler.fit_transform(X[:, :self.input_size])
        seqs = self._build_sequences(X_scaled)
        
        self.model = TeamFormLSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
        ).to(self.device)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
        criterion = nn.HuberLoss()
        
        X_t = torch.FloatTensor(seqs).to(self.device)
        y_t = torch.FloatTensor(y).to(self.device)
        
        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            preds = self.model(X_t)
            loss = criterion(preds, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step(loss)
            if epoch % 10 == 0:
                logger.debug(f"LSTM epoch {epoch}, loss={loss.item():.4f}")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.zeros(len(X))
        X_scaled = self.scaler.transform(X[:, :self.input_size])
        seqs = self._build_sequences(X_scaled)
        X_t = torch.FloatTensor(seqs).to(self.device)
        self.model.eval()
        with torch.no_grad():
            return self.model(X_t).cpu().numpy()
    
    def save(self, path: Path):
        torch.save(self.model.state_dict(), path / "lstm_weights.pt")
        pickle.dump(self.scaler, open(path / "lstm_scaler.pkl", "wb"))
    
    def load(self, path: Path):
        self.model = TeamFormLSTM(self.input_size, self.hidden_size, self.num_layers)
        self.model.load_state_dict(torch.load(path / "lstm_weights.pt", map_location="cpu"))
        self.model.eval()
        self.scaler = pickle.load(open(path / "lstm_scaler.pkl", "rb"))


# ─────────────────────────────────────────────
# XGBOOST MODEL
# ─────────────────────────────────────────────

XGB_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.02,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "early_stopping_rounds": 50,
    "eval_metric": "mae",
    "random_state": 42,
}

LGB_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.02,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 20,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "objective": "regression_l1",
    "metric": "mae",
    "random_state": 42,
    "verbose": -1,
}


# ─────────────────────────────────────────────
# ENSEMBLE MODEL
# ─────────────────────────────────────────────

class NBAEnsemble:
    """
    Stacked ensemble combining XGBoost, LightGBM, LSTM, and ELO.
    
    Training strategy: TimeSeriesSplit (never train on future data).
    Meta-model: Ridge regression on out-of-fold predictions.
    """
    
    FEATURE_COLS = [
        # Rolling form
        "PTS_last3", "PTS_last5", "PTS_last10",
        "OPP_PTS_last3", "OPP_PTS_last5", "OPP_PTS_last10",
        "MOV_last3", "MOV_last5", "MOV_last10",
        "FG_PCT_last5", "FG3_PCT_last5",
        # Team efficiency
        "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE", "TS_PCT",
        "TM_TOV_PCT", "OREB_PCT", "pyth_win_pct",
        # ELO
        "pre_home_elo", "pre_away_elo", "elo_spread",
        # Situational
        "days_rest", "is_b2b", "is_home", "away_altitude_penalty",
        # Injury
        "injury_bpm_lost", "players_out", "stars_out",
        # Market
        "consensus_home_spread", "spread_variance",
    ]
    
    LSTM_FEATURE_COLS = [
        "PTS_last3", "OPP_PTS_last3", "MOV_last3",
        "FG_PCT_last5", "FG3_PCT_last5",
        "OFF_RATING", "DEF_RATING", "NET_RATING",
        "days_rest", "is_b2b", "is_home", "elo_spread",
    ]
    
    def __init__(self, edge_threshold: float = 2.5):
        self.edge_threshold = edge_threshold
        self.xgb_model = None
        self.lgb_model = None
        self.lstm_model = None
        self.meta_model = None
        self.feature_importances_ = None
        self.is_fitted = False
    
    def _prep_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, list]:
        """Prepare feature matrix, filling missing with medians."""
        available = [c for c in self.FEATURE_COLS if c in df.columns]
        missing = [c for c in self.FEATURE_COLS if c not in df.columns]
        if missing:
            logger.warning(f"Missing features: {missing}")
        X = df[available].copy()
        X = X.fillna(X.median())
        return X.values, available
    
    def train(self, df: pd.DataFrame, target_col: str = "actual_margin"):
        """
        Train the full ensemble using TimeSeriesSplit.
        target_col: actual home margin (positive = home won by X)
        """
        logger.info("Training NBAEnsemble...")
        df = df.sort_values("game_date" if "game_date" in df.columns else "GAME_DATE")
        
        X, feat_cols = self._prep_features(df)
        y = df[target_col].values
        
        tscv = TimeSeriesSplit(n_splits=5)
        oof_xgb = np.zeros(len(X))
        oof_lgb = np.zeros(len(X))
        oof_lstm = np.zeros(len(X))
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            logger.info(f"Fold {fold+1}/5 | Train: {len(train_idx)} | Val: {len(val_idx)}")
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            
            # XGBoost
            xgb_fold = xgb.XGBRegressor(**XGB_PARAMS)
            xgb_fold.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            oof_xgb[val_idx] = xgb_fold.predict(X_val)
            
            # LightGBM
            lgb_fold = lgb.LGBMRegressor(**LGB_PARAMS)
            lgb_fold.fit(X_tr, y_tr,
                        eval_set=[(X_val, y_val)],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
            oof_lgb[val_idx] = lgb_fold.predict(X_val)
            
            # LSTM (last fold only for speed — in prod train all)
            if fold == 4:
                lstm_cols = [c for c in self.LSTM_FEATURE_COLS if c in feat_cols]
                lstm_idx = [feat_cols.index(c) for c in lstm_cols]
                lstm = LSTMWrapper(input_size=len(lstm_idx), seq_len=10, epochs=30)
                lstm.fit(X_tr[:, lstm_idx], y_tr)
                oof_lstm[val_idx] = lstm.predict(X_val[:, lstm_idx])
                self.lstm_model = lstm
        
        # Train final base models on full data
        logger.info("Training final base models on full dataset...")
        self.xgb_model = xgb.XGBRegressor(**{
            **XGB_PARAMS, 
            "early_stopping_rounds": None,
            "n_estimators": 800
        })
        self.xgb_model.fit(X, y)
        
        self.lgb_model = lgb.LGBMRegressor(**{**LGB_PARAMS, "n_estimators": 800})
        self.lgb_model.fit(X, y)
        
        if self.lstm_model is None:
            lstm_cols = [c for c in self.LSTM_FEATURE_COLS if c in feat_cols]
            lstm_idx = [feat_cols.index(c) for c in lstm_cols]
            self.lstm_model = LSTMWrapper(input_size=len(lstm_idx), seq_len=10, epochs=50)
            self.lstm_model.fit(X[:, lstm_idx], y)
        
        # Meta-model (stacking)
        elo_col = "elo_spread" if "elo_spread" in feat_cols else None
        oof_elo = df["elo_spread"].values if elo_col else np.zeros(len(X))
        
        meta_X = np.column_stack([oof_xgb, oof_lgb, oof_lstm, oof_elo])
        self.meta_model = RidgeCV(alphas=[0.1, 1.0, 10.0])
        self.meta_model.fit(meta_X, y)
        
        logger.info(f"Meta-model coefficients: {self.meta_model.coef_}")
        logger.info(f"Meta-model alpha: {self.meta_model.alpha_}")
        
        self.is_fitted = True
        self.feat_cols_ = feat_cols
        
        logger.info("Ensemble training complete.")
        return self
    
    def predict_game(
        self, 
        game_features: pd.Series,
        vegas_spread: float,
        game_id: str = "",
        home_team: str = "",
        away_team: str = "",
        game_date: str = "",
    ) -> GamePrediction:
        """Generate full prediction for a single game."""
        if not self.is_fitted:
            raise RuntimeError("Model not trained. Call .train() first.")
        
        X = game_features[self.feat_cols_].fillna(0).values.reshape(1, -1)
        
        xgb_pred = float(self.xgb_model.predict(X)[0])
        lgb_pred = float(self.lgb_model.predict(X)[0])
        
        lstm_cols = [c for c in self.LSTM_FEATURE_COLS if c in self.feat_cols_]
        lstm_idx = [self.feat_cols_.index(c) for c in lstm_cols]
        lstm_pred = float(self.lstm_model.predict(X[:, lstm_idx])[0])
        
        elo_pred = float(game_features.get("elo_spread", 0))
        
        meta_X = np.array([[xgb_pred, lgb_pred, lstm_pred, elo_pred]])
        model_spread = float(self.meta_model.predict(meta_X)[0])
        
        # Convert margin to cover probability (logistic CDF)
        edge = model_spread - vegas_spread
        cover_prob = 1 / (1 + np.exp(-edge / 3.5))  # ~3.5pt = 1 sigma NBA
        
        # Confidence: agreement between models (low spread = high confidence)
        model_preds = np.array([xgb_pred, lgb_pred, lstm_pred, elo_pred])
        confidence = float(1 - np.std(model_preds) / (np.abs(np.mean(model_preds)) + 1e-6))
        confidence = float(np.clip(confidence, 0, 1))
        
        # Betting decision
        bet_flag = abs(edge) >= self.edge_threshold and confidence > 0.55
        if bet_flag:
            if edge > 0:
                suggested_bet = f"HOME {vegas_spread:+.1f}"
            else:
                suggested_bet = f"AWAY {-vegas_spread:+.1f}"
        else:
            suggested_bet = "NO BET"
        
        return GamePrediction(
            game_id=game_id,
            home_team=home_team,
            away_team=away_team,
            game_date=game_date,
            model_spread=round(model_spread, 2),
            home_cover_prob=round(cover_prob, 4),
            away_cover_prob=round(1 - cover_prob, 4),
            vegas_spread=vegas_spread,
            edge=round(edge, 2),
            confidence=round(confidence, 4),
            bet_flag=bet_flag,
            suggested_bet=suggested_bet,
            xgb_spread=round(xgb_pred, 2),
            lgb_spread=round(lgb_pred, 2),
            lstm_spread=round(lstm_pred, 2),
            elo_spread=round(elo_pred, 2),
        )
    
    def save(self):
        """Serialize all models to disk."""
        logger.info("Saving ensemble models...")
        self.xgb_model.save_model(str(MODELS_DIR / "xgb_model.json"))
        self.lgb_model.booster_.save_model(str(MODELS_DIR / "lgb_model.txt"))
        pickle.dump(self.meta_model, open(MODELS_DIR / "meta_model.pkl", "wb"))
        if self.lstm_model:
            self.lstm_model.save(MODELS_DIR)
        json.dump(self.feat_cols_, open(MODELS_DIR / "feature_cols.json", "w"))
        json.dump({
            "edge_threshold": self.edge_threshold,
            "meta_coefs": list(self.meta_model.coef_),
            "meta_alpha": float(self.meta_model.alpha_),
        }, open(MODELS_DIR / "ensemble_config.json", "w"))
        logger.info("All models saved.")
    
    def load(self):
        """Load all models from disk."""
        self.xgb_model = xgb.XGBRegressor()
        self.xgb_model.load_model(str(MODELS_DIR / "xgb_model.json"))
        
        self.lgb_model = lgb.LGBMRegressor()
        self.lgb_model = lgb.Booster(model_file=str(MODELS_DIR / "lgb_model.txt"))
        
        self.meta_model = pickle.load(open(MODELS_DIR / "meta_model.pkl", "rb"))
        self.feat_cols_ = json.load(open(MODELS_DIR / "feature_cols.json"))
        
        config = json.load(open(MODELS_DIR / "ensemble_config.json"))
        self.edge_threshold = config["edge_threshold"]
        
        lstm_cols = [c for c in self.LSTM_FEATURE_COLS if c in self.feat_cols_]
        self.lstm_model = LSTMWrapper(input_size=len(lstm_cols))
        self.lstm_model.load(MODELS_DIR)
        
        self.is_fitted = True
        logger.info("Ensemble loaded from disk.")
        return self


if __name__ == "__main__":
    logger.info("Ensemble module loaded. Run training/train_all.py to train.")
