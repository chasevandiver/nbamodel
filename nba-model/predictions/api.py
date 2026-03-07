"""
FastAPI — NBA Edge API + Frontend
Serves the dashboard HTML at / and prediction data via /api/*
"""

import os
import asyncio
from datetime import date, datetime
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import text

from data.database import get_db, Prediction, Game

app = FastAPI(title="NBA Edge API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Path to the frontend HTML file
FRONTEND_HTML = Path(__file__).parent.parent / "webapp" / "src" / "pages" / "index.html"


# =============================================================================
# STARTUP — auto-init DB and seed today's games
# =============================================================================

@app.on_event("startup")
async def startup():
    try:
        from data.database import init_db
        init_db()
    except Exception as e:
        print(f"DB init error: {e}")

    asyncio.create_task(_seed_todays_games())


async def _seed_todays_games():
    await asyncio.sleep(5)
    try:
        from data.database import get_session
        from data.ingest import fetch_todays_games

        session = get_session()
        today = date.today()

        existing = session.query(Game).filter(Game.game_date == today).count()
        if existing > 0:
            print(f"Already have {existing} games for today, skipping seed.")
            session.close()
            return

        print("Fetching today's games from balldontlie...")
        todays_games = fetch_todays_games()

        if todays_games.empty:
            print("No games today.")
            session.close()
            return

        added = 0
        for _, row in todays_games.iterrows():
            game_id = str(row.get("GAME_ID", ""))
            if not game_id:
                continue
            if session.query(Game).filter_by(game_id=game_id).first():
                continue

            game = Game(
                game_id=game_id,
                season="2024-25",
                game_date=today,
                home_team_id=row.get("HOME_TEAM_ABBREVIATION", ""),
                away_team_id=row.get("VISITOR_TEAM_ABBREVIATION", ""),
                home_score=row.get("HOME_TEAM_SCORE"),
                away_score=row.get("VISITOR_TEAM_SCORE"),
                status=str(row.get("GAME_STATUS_TEXT", "scheduled")),
            )
            session.add(game)
            added += 1

        session.commit()
        session.close()
        print(f"Seeded {added} games for {today}.")

    except Exception as e:
        print(f"Seed error: {e}")


# =============================================================================
# FRONTEND
# =============================================================================

@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    if FRONTEND_HTML.exists():
        return HTMLResponse(content=FRONTEND_HTML.read_text(), status_code=200)
    return HTMLResponse(content="""
    <html><body style="background:#070910;color:#dde3f2;font-family:monospace;padding:40px">
    <h1>NBA Edge API</h1>
    <p>Frontend HTML not found. API is running.</p>
    <p>Check <a href="/api/health" style="color:#00e676">/api/health</a></p>
    </body></html>
    """, status_code=200)


# =============================================================================
# API ROUTES
# =============================================================================

@app.get("/api/health")
def health_check(db: Session = Depends(get_db)):
    try:
        game_count = db.execute(text("SELECT COUNT(*) FROM games")).scalar()
        pred_count = db.execute(text("SELECT COUNT(*) FROM predictions")).scalar()
        return {
            "status": "ok",
            "timestamp": datetime.utcnow().isoformat(),
            "database": "connected",
            "games_in_db": game_count,
            "predictions_in_db": pred_count,
        }
    except Exception as e:
        return {"status": "ok", "database": "error", "error": str(e)}


@app.get("/api/predictions/today")
def get_today_predictions(db: Session = Depends(get_db)):
    today = date.today()
    games_today = db.query(Game).filter(Game.game_date == today).all()

    if not games_today:
        return {"date": str(today), "games": [], "message": "No games found for today yet."}

    predictions = db.query(Prediction).join(Game).filter(Game.game_date == today).all()

    if not predictions:
        return {
            "date": str(today),
            "games": [
                {
                    "game_id": g.game_id,
                    "home_team": g.home_team_id,
                    "away_team": g.away_team_id,
                    "status": g.status,
                }
                for g in games_today
            ],
            "message": "Games loaded, predictions not yet generated.",
        }

    return {
        "date": str(today),
        "games": [
            {
                "game_id": p.game_id,
                "predicted_margin": p.predicted_margin,
                "home_cover_prob": p.home_cover_prob,
                "vegas_spread": p.vegas_spread,
                "edge": p.edge,
                "confidence": p.confidence_score,
                "recommended_bet": p.is_recommended_bet,
                "kelly_fraction": p.kelly_fraction,
                "suggested_units": p.suggested_units,
            }
            for p in predictions
        ],
    }


@app.get("/api/games/today")
def get_todays_games(db: Session = Depends(get_db)):
    today = date.today()
    games = db.query(Game).filter(Game.game_date == today).all()
    return {
        "date": str(today),
        "count": len(games),
        "games": [
            {
                "game_id": g.game_id,
                "home_team": g.home_team_id,
                "away_team": g.away_team_id,
                "status": g.status,
                "home_score": g.home_score,
                "away_score": g.away_score,
            }
            for g in games
        ],
    }


@app.get("/api/predictions/{game_id}")
def get_game_prediction(game_id: str, db: Session = Depends(get_db)):
    pred = db.query(Prediction).filter(Prediction.game_id == game_id).first()
    if not pred:
        raise HTTPException(404, "Prediction not found")
    return pred


@app.get("/api/model/stats")
def get_model_stats(db: Session = Depends(get_db)):
    try:
        result = db.execute(text("""
            SELECT
                COUNT(*) FILTER (WHERE is_recommended_bet = TRUE) as total_bets,
                AVG(edge) FILTER (WHERE is_recommended_bet = TRUE) as avg_edge
            FROM predictions
        """)).fetchone()
        return {
            "total_bets": result[0] or 0,
            "avg_edge": float(result[1] or 0),
        }
    except Exception as e:
        return {"error": str(e)}
