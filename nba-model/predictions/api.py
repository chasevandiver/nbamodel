"""
FastAPI Predictions Endpoint
Serves today's predictions and model stats to the webapp.
"""

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel
from datetime import date, datetime
from typing import Optional
import os

from data.database import get_db, Prediction, Game

app = FastAPI(title="NBA Edge API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "online", "model_version": os.getenv("MODEL_VERSION", "v1.0")}


@app.get("/api/predictions/today")
def get_today_predictions(db: Session = Depends(get_db)):
    """Return today's predictions with game context."""
    today = date.today()
    predictions = db.query(Prediction).join(Game).filter(
        Game.game_date == today
    ).all()

    return [
        {
            "game_id": p.game_id,
            "predicted_margin": p.predicted_margin,
            "home_cover_prob": p.home_cover_prob,
            "model_spread": p.model_spread,
            "vegas_spread": p.vegas_spread,
            "edge": p.edge,
            "confidence": p.confidence,
            "recommended_bet": p.recommended_bet,
            "kelly_fraction": p.kelly_fraction,
            "suggested_units": p.suggested_units,
            "gbm_margin": p.gbm_margin,
            "lstm_margin": p.lstm_margin,
            "elo_margin": p.elo_margin,
        }
        for p in predictions
    ]


@app.get("/api/predictions/{game_id}")
def get_game_prediction(game_id: str, db: Session = Depends(get_db)):
    pred = db.query(Prediction).filter(Prediction.game_id == game_id).first()
    if not pred:
        raise HTTPException(404, "Prediction not found")
    return pred


@app.get("/api/model/stats")
def get_model_stats(db: Session = Depends(get_db)):
    """Return season-level model performance stats."""
    from sqlalchemy import text
    result = db.execute(text("""
        SELECT
            COUNT(*) FILTER (WHERE recommended_bet != 'NO_BET') as total_bets,
            COUNT(*) FILTER (WHERE covered = TRUE AND recommended_bet = 'HOME_COVER') +
            COUNT(*) FILTER (WHERE covered = FALSE AND recommended_bet = 'AWAY_COVER') as wins,
            AVG(clv) FILTER (WHERE clv IS NOT NULL) as avg_clv
        FROM predictions
        WHERE recommended_bet != 'NO_BET' AND covered IS NOT NULL
    """)).fetchone()
    if not result or result[0] == 0:
        return {"total_bets": 0, "ats_win_rate": 0.5, "avg_clv": 0}
    wins = result[1] or 0
    total = result[0] or 1
    return {
        "total_bets": total,
        "wins": wins,
        "losses": total - wins,
        "ats_win_rate": wins / total,
        "avg_clv": float(result[2] or 0),
    }


@app.get("/api/model/history")
def get_model_history(seasons: int = 3, db: Session = Depends(get_db)):
    """Return historical performance by season."""
    from sqlalchemy import text
    rows = db.execute(text("""
        SELECT
            g.season,
            COUNT(*) FILTER (WHERE p.recommended_bet != 'NO_BET') as bets,
            COUNT(*) FILTER (
                WHERE p.recommended_bet = 'HOME_COVER' AND p.covered = TRUE
                   OR p.recommended_bet = 'AWAY_COVER' AND p.covered = FALSE
            ) as wins
        FROM predictions p
        JOIN games g ON g.game_id = p.game_id
        WHERE p.covered IS NOT NULL
        GROUP BY g.season
        ORDER BY g.season DESC
        LIMIT :limit
    """), {"limit": seasons}).fetchall()
    return [
        {"season": r[0], "bets": r[1], "wins": r[2],
         "win_rate": round(r[2]/r[1], 3) if r[1] > 0 else 0.5}
        for r in rows
    ]
