"""
Full Ensemble Training Pipeline
Run: python training/train_ensemble.py [--seasons 5] [--optimize]
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from loguru import logger
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

from data.database import SessionLocal, init_db
from features.pipeline import FeaturePipeline
from models.gradient_boost import GradientBoostModel
from models.lstm_model import LSTMModel
from models.elo_system import EloSystem
from models.ensemble import EnsembleModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", type=int, default=5, help="Number of seasons to train on")
    p.add_argument("--optimize", action="store_true", help="Run Optuna hyperparameter search")
    p.add_argument("--skip-lstm", action="store_true", help="Skip LSTM training (faster)")
    p.add_argument("--model-dir", default="models/saved")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.model_dir, exist_ok=True)

    db = SessionLocal()
    pipeline = FeaturePipeline(db)

    # ── 1. Build feature matrix ──────────────────────────────────────────────
    current_year = 2024
    start_year = current_year - args.seasons
    logger.info(f"Building features for seasons {start_year}–{current_year}...")

    all_features = []
    for season in range(start_year, current_year):
        logger.info(f"  Season {season}...")
        season_features = pipeline.build_features(season=season)
        if not season_features.empty:
            all_features.append(season_features)

    if not all_features:
        logger.error("No training data found. Run scripts/historical_pull.py first.")
        return

    data = pd.concat(all_features, ignore_index=True)
    data = data.sort_values("game_date").reset_index(drop=True)

    # Drop games without target
    data = data.dropna(subset=["home_margin"])
    logger.info(f"Training on {len(data)} completed games")

    feature_cols = pipeline.get_feature_names()
    X = data[feature_cols]
    y = data["home_margin"]

    # ── 2. Train ELO system ──────────────────────────────────────────────────
    logger.info("Training ELO system...")
    elo = EloSystem()
    elo.fit_historical(data[["game_date", "home_team", "away_team",
                              "home_score", "away_score", "season"]].dropna())
    elo_features = elo.add_elo_features(data)
    data = data.merge(elo_features, on="game_id", how="left")
    elo_margin_col = data["elo_predicted_margin"]

    # ── 3. Train GBM with out-of-fold predictions ───────────────────────────
    logger.info("Training GBM model...")
    tscv = TimeSeriesSplit(n_splits=5)
    gbm_oof = np.zeros(len(data))

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        logger.info(f"  GBM fold {fold+1}/5...")
        fold_gbm = GradientBoostModel(model_dir=args.model_dir)
        fold_gbm.fit(X.iloc[train_idx], y.iloc[train_idx],
                     optimize=False)  # No optimize for OOF, final model optimizes
        gbm_oof[val_idx] = fold_gbm.predict(X.iloc[val_idx])

    gbm_oof_mae = mean_absolute_error(y, gbm_oof)
    logger.info(f"GBM OOF MAE: {gbm_oof_mae:.3f}")

    # Train final GBM on all data
    final_gbm = GradientBoostModel(model_dir=args.model_dir)
    final_gbm.fit(X, y, optimize=args.optimize)
    final_gbm.save()

    # Feature importance
    importance = final_gbm.get_feature_importance().head(20)
    logger.info("Top 20 features:")
    logger.info(importance[["combined"]].to_string())

    # ── 4. Train LSTM ────────────────────────────────────────────────────────
    lstm_oof = np.zeros(len(data))
    if not args.skip_lstm:
        logger.info("Building LSTM sequences...")
        from sqlalchemy import text
        team_stats = pd.read_sql(text("""
            SELECT tgs.team, g.game_date, tgs.off_rtg, tgs.def_rtg, tgs.net_rtg,
                   tgs.pace, tgs.efg_pct, tgs.tov_pct, tgs.oreb_pct, tgs.ft_rate,
                   CASE WHEN tgs.is_home THEN g.home_margin ELSE -g.home_margin END as margin
            FROM team_game_stats tgs JOIN games g ON g.game_id = tgs.game_id
            WHERE g.is_completed = TRUE
        """), db.bind)

        lstm = LSTMModel(model_dir=args.model_dir)
        home_seqs, away_seqs, seq_targets = lstm.build_sequences(data, team_stats)

        # OOF for LSTM (simplified: train on first 80%, predict last 20%)
        split = int(len(seq_targets) * 0.8)
        lstm.fit(home_seqs[:split], away_seqs[:split], seq_targets[:split])
        if split < len(seq_targets):
            lstm_oof_preds = lstm.predict(home_seqs[split:], away_seqs[split:])
            # Align back to data index (approximate)
            n_valid = len(data) - split
            lstm_oof[-n_valid:] = lstm_oof_preds[:n_valid]
        lstm.save()
    else:
        logger.info("Skipping LSTM (--skip-lstm flag set)")
        lstm_oof = gbm_oof * 0.9  # Fallback

    # ── 5. Train Ensemble Meta-Model ─────────────────────────────────────────
    logger.info("Training ensemble meta-model...")
    ensemble_input = pd.DataFrame({
        "gbm_margin": gbm_oof,
        "lstm_margin": lstm_oof,
        "elo_margin": elo_margin_col.values,
    })
    ensemble = EnsembleModel(model_dir=args.model_dir)
    ensemble.fit(ensemble_input, y)
    ensemble.save()

    # ── 6. Final evaluation ──────────────────────────────────────────────────
    logger.info("\n=== TRAINING SUMMARY ===")
    final_preds = ensemble.predict_batch(
        ensemble_input.assign(game_id=data["game_id"]),
        vegas_spreads=data.get("close_spread", pd.Series(np.zeros(len(data))))
    )
    final_preds = final_preds.merge(
        data[["game_id", "home_margin"]].rename(columns={"home_margin": "actual"}),
        on="game_id", how="left"
    )
    final_preds["correct_direction"] = (
        (final_preds["predicted_margin"] > 0) == (final_preds["actual"] > 0)
    )
    logger.info(f"Direction accuracy: {final_preds['correct_direction'].mean():.1%}")

    if "close_spread" in data.columns:
        final_preds = final_preds.merge(data[["game_id", "close_spread"]], on="game_id", how="left")
        final_preds["covered"] = (
            final_preds["actual"] + final_preds["close_spread"] > 0
        )
        bets = final_preds[final_preds["recommended_bet"] != "NO_BET"].copy()
        bets["won"] = (
            ((bets["recommended_bet"] == "HOME_COVER") & bets["covered"]) |
            ((bets["recommended_bet"] == "AWAY_COVER") & ~bets["covered"])
        )
        if len(bets) > 0:
            logger.info(f"In-sample ATS record (bets only): {bets['won'].sum()}-{(~bets['won']).sum()} "
                        f"({bets['won'].mean():.1%})")

    logger.info("Training complete! Models saved to models/saved/")
    db.close()


if __name__ == "__main__":
    main()
