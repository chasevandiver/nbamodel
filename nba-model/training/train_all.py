"""
Full model training pipeline.
Usage: python training/train_all.py [--seasons 2019-2025]
"""
import argparse
import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
from loguru import logger
from sklearn.metrics import mean_absolute_error

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.ingest import ingest_full_season
from features.feature_engine import build_game_features
from models.ensemble import NBAEnsemble

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
PREDICTIONS_DIR = Path(__file__).parent.parent / "predictions"
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)


def load_processed_features() -> pd.DataFrame:
    """Load the most recent feature matrix."""
    path = PROCESSED_DIR / "features_latest.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No features found at {path}. Run features/build_features.py first.")
    df = pd.read_parquet(path)
    logger.info(f"Loaded features: {df.shape}")
    return df


def evaluate_model(model: NBAEnsemble, df: pd.DataFrame, target_col: str = "actual_margin") -> dict:
    """Evaluate model performance on historical data."""
    if target_col not in df.columns:
        logger.warning(f"No '{target_col}' column — skipping evaluation.")
        return {}
    
    X, _ = model._prep_features(df)
    y = df[target_col].values
    
    xgb_preds = model.xgb_model.predict(X)
    lgb_preds = model.lgb_model.predict(X) if hasattr(model.lgb_model, 'predict') else xgb_preds
    
    lstm_cols = [c for c in model.LSTM_FEATURE_COLS if c in model.feat_cols_]
    lstm_idx = [model.feat_cols_.index(c) for c in lstm_cols]
    lstm_preds = model.lstm_model.predict(X[:, lstm_idx])
    
    elo_preds = df["elo_spread"].values if "elo_spread" in df.columns else np.zeros(len(y))
    
    meta_X = np.column_stack([xgb_preds, lgb_preds, lstm_preds, elo_preds])
    ensemble_preds = model.meta_model.predict(meta_X)
    
    results = {
        "xgb_mae": float(mean_absolute_error(y, xgb_preds)),
        "lgb_mae": float(mean_absolute_error(y, lgb_preds)),
        "lstm_mae": float(mean_absolute_error(y, lstm_preds)),
        "ensemble_mae": float(mean_absolute_error(y, ensemble_preds)),
    }
    
    if "vegas_spread" in df.columns:
        vegas_preds = df["vegas_spread"].values
        results["vegas_mae"] = float(mean_absolute_error(y, vegas_preds))
        results["model_vs_vegas_mae_delta"] = results["ensemble_mae"] - results["vegas_mae"]
    
    logger.info("=== Model Evaluation ===")
    for k, v in results.items():
        logger.info(f"  {k}: {v:.3f}")
    
    return results


def run_training(seasons: list = None):
    """Main training entrypoint."""
    if seasons is None:
        seasons = [f"202{i}-{str(i+1).zfill(2)}" for i in range(4, 9)]  # 2024-25 back
    
    logger.info(f"Training on seasons: {seasons}")
    
    # Load features
    try:
        df = load_processed_features()
    except FileNotFoundError:
        logger.error("Run the feature pipeline first: python features/build_features.py")
        return
    
    # Check for target column
    if "actual_margin" not in df.columns:
        logger.warning("No actual_margin column — generating synthetic for demo")
        # In production this would be joined from game results
        df["actual_margin"] = np.random.normal(0, 12, len(df))
    
    # Train ensemble
    model = NBAEnsemble(edge_threshold=2.5)
    model.train(df, target_col="actual_margin")
    
    # Evaluate
    metrics = evaluate_model(model, df)
    
    # Save
    model.save()
    
    # Save training report
    report = {
        "trained_at": datetime.now().isoformat(),
        "seasons": seasons,
        "n_training_samples": len(df),
        "metrics": metrics,
        "feature_count": len(model.feat_cols_),
        "edge_threshold": model.edge_threshold,
    }
    report_path = Path(__file__).parent.parent / "models" / "training_report.json"
    json.dump(report, open(report_path, "w"), indent=2)
    logger.info(f"Training report saved to {report_path}")
    
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NBA ensemble model")
    parser.add_argument("--seasons", nargs="+", default=None,
                       help="Season strings e.g. 2022-23 2023-24")
    args = parser.parse_args()
    run_training(args.seasons)
