"""
FastAPI — NBA Edge API + Frontend
Serves the dashboard HTML at / and prediction data via /api/*
Auto-seeds today's games and generates predictions using trained models.
"""

import os
import pickle
import asyncio
import numpy as np
import pandas as pd
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session
from sqlalchemy import text

from data.database import get_db, get_session, Prediction, Game, init_db

app = FastAPI(title="NBA Edge API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

FRONTEND_HTML = Path(__file__).parent.parent / "webapp" / "src" / "pages" / "index.html"
MODEL_DIR = Path(__file__).parent.parent / "models" / "saved"

# =============================================================================
# MODEL LOADING
# =============================================================================

_lgbm_model = None
_elo_ratings = None


def load_models():
    global _lgbm_model, _elo_ratings
    lgbm_path = MODEL_DIR / "lgbm_model.pkl"
    elo_path = MODEL_DIR / "elo_ratings.pkl"

    if lgbm_path.exists():
        with open(lgbm_path, "rb") as f:
            _lgbm_model = pickle.load(f)
        print(f"LightGBM loaded. MAE: {_lgbm_model.get('mae', 'unknown'):.2f}")
    else:
        print(f"WARNING: No LightGBM model at {lgbm_path}")

    if elo_path.exists():
        with open(elo_path, "rb") as f:
            _elo_ratings = pickle.load(f)
        print(f"ELO loaded for {len(_elo_ratings)} teams")
    else:
        print(f"WARNING: No ELO ratings at {elo_path}")


def predict_game(home_team: str, away_team: str, session) -> dict:
    """Generate prediction for a single game."""
    from scipy.stats import norm

    HOME_ADV_ELO = 75.0
    MEAN_ELO = 1500.0

    # ELO prediction
    elo_home = (_elo_ratings or {}).get(home_team, MEAN_ELO)
    elo_away = (_elo_ratings or {}).get(away_team, MEAN_ELO)
    elo_margin = ((elo_home + HOME_ADV_ELO) - elo_away) / 28.0

    # LightGBM prediction
    lgbm_margin = elo_margin
    if _lgbm_model:
        try:
            df = pd.read_sql(text("""
                SELECT game_date, home_team, away_team, home_score, away_score, home_margin
                FROM games WHERE is_completed = TRUE AND home_score IS NOT NULL
                ORDER BY game_date DESC LIMIT 2000
            """), session.bind)
            df["game_date"] = pd.to_datetime(df["game_date"])

            def rolling_stats(team, n=10):
                past = df[(df["home_team"] == team) | (df["away_team"] == team)].head(n)
                if len(past) < 3:
                    return None
                pts_for, pts_against, margins = [], [], []
                for _, g in past.iterrows():
                    if g["home_team"] == team:
                        pts_for.append(g["home_score"])
                        pts_against.append(g["away_score"])
                        margins.append(g["home_margin"])
                    else:
                        pts_for.append(g["away_score"])
                        pts_against.append(g["home_score"])
                        margins.append(-g["home_margin"])
                return {
                    "pts_for": np.mean(pts_for),
                    "pts_against": np.mean(pts_against),
                    "margin": np.mean(margins),
                    "win_pct": np.mean([1 if m > 0 else 0 for m in margins]),
                    "pts_for_l3": np.mean(pts_for[-3:]),
                    "pts_against_l3": np.mean(pts_against[-3:]),
                    "margin_l3": np.mean(margins[-3:]),
                    "pts_for_l5": np.mean(pts_for[-5:]),
                    "pts_against_l5": np.mean(pts_against[-5:]),
                    "margin_l5": np.mean(margins[-5:]),
                }

            hs = rolling_stats(home_team)
            as_ = rolling_stats(away_team)

            if hs and as_:
                feat = pd.DataFrame([{
                    "home_pts_for": hs["pts_for"],
                    "home_pts_against": hs["pts_against"],
                    "home_margin": hs["margin"],
                    "home_win_pct": hs["win_pct"],
                    "home_pts_for_l3": hs["pts_for_l3"],
                    "home_pts_against_l3": hs["pts_against_l3"],
                    "home_margin_l3": hs["margin_l3"],
                    "home_pts_for_l5": hs["pts_for_l5"],
                    "home_pts_against_l5": hs["pts_against_l5"],
                    "home_margin_l5": hs["margin_l5"],
                    "away_pts_for": as_["pts_for"],
                    "away_pts_against": as_["pts_against"],
                    "away_margin": as_["margin"],
                    "away_win_pct": as_["win_pct"],
                    "away_pts_for_l3": as_["pts_for_l3"],
                    "away_pts_against_l3": as_["pts_against_l3"],
                    "away_margin_l3": as_["margin_l3"],
                    "away_pts_for_l5": as_["pts_for_l5"],
                    "away_pts_against_l5": as_["pts_against_l5"],
                    "away_margin_l5": as_["margin_l5"],
                    "margin_diff": hs["margin"] - as_["margin"],
                    "margin_diff_l3": hs["margin_l3"] - as_["margin_l3"],
                    "margin_diff_l5": hs["margin_l5"] - as_["margin_l5"],
                    "pts_for_diff": hs["pts_for"] - as_["pts_for"],
                    "pts_against_diff": hs["pts_against"] - as_["pts_against"],
                    "win_pct_diff": hs["win_pct"] - as_["win_pct"],
                    "home_advantage": 3.0,
                    "season": 2025,
                }])
                lgbm_margin = float(_lgbm_model["model"].predict(feat)[0])
        except Exception as e:
            print(f"LightGBM prediction error: {e}")

    predicted_margin = round(0.6 * lgbm_margin + 0.4 * elo_margin, 2)
    sigma = 11.0
    home_cover_prob = float(norm.cdf(predicted_margin / sigma))
    away_cover_prob = 1.0 - home_cover_prob
    is_recommended = abs(predicted_margin) >= 3.0
    recommended_side = "home" if predicted_margin >= 3.0 else ("away" if predicted_margin <= -3.0 else "none")

    return {
        "predicted_margin": predicted_margin,
        "lgbm_margin": round(lgbm_margin, 2),
        "elo_margin": round(elo_margin, 2),
        "home_cover_prob": round(home_cover_prob, 4),
        "away_cover_prob": round(away_cover_prob, 4),
        "edge": round(predicted_margin, 2),
        "confidence_score": round(min(abs(predicted_margin) / 15.0, 1.0), 4),
        "is_recommended_bet": is_recommended,
        "recommended_side": recommended_side,
        "suggested_units": round(min(abs(predicted_margin) / 10.0, 3.0), 1),
    }


# =============================================================================
# STARTUP
# =============================================================================

@app.on_event("startup")
async def startup():
    try:
        init_db()
    except Exception as e:
        print(f"DB init error: {e}")
    load_models()
    asyncio.create_task(_seed_and_predict())


async def _seed_and_predict():
    await asyncio.sleep(5)
    try:
        from data.ingest import fetch_todays_games
        session = get_session()
        today = date.today()

        existing = session.query(Game).filter(Game.game_date == today).count()
        if existing == 0:
            print("Fetching today's games...")
            todays_games = fetch_todays_games()
            if not todays_games.empty:
                added = 0
                for _, row in todays_games.iterrows():
                    game_id = str(row.get("GAME_ID", ""))
                    if not game_id or session.query(Game).filter_by(game_id=game_id).first():
                        continue
                    game = Game(
                        game_id=game_id,
                        season=2025,
                        game_date=today,
                        home_team=row.get("HOME_TEAM_ABBREVIATION", ""),
                        away_team=row.get("VISITOR_TEAM_ABBREVIATION", ""),
                        home_team_id=row.get("HOME_TEAM_ABBREVIATION", ""),
                        away_team_id=row.get("VISITOR_TEAM_ABBREVIATION", ""),
                        status=str(row.get("GAME_STATUS_TEXT", "scheduled")),
                        is_completed=False,
                    )
                    session.add(game)
                    added += 1
                session.commit()
                print(f"Seeded {added} games for {today}")

        # Generate predictions
        games = session.query(Game).filter(Game.game_date == today).all()
        preds_added = 0
        for game in games:
            if session.query(Prediction).filter_by(game_id=game.game_id).first():
                continue
            home = game.home_team or game.home_team_id
            away = game.away_team or game.away_team_id
            if not home or not away:
                continue
            try:
                pred_data = predict_game(home, away, session)
                session.add(Prediction(game_id=game.game_id, model_version="v1.0", **pred_data))
                preds_added += 1
            except Exception as e:
                print(f"Prediction error {game.game_id}: {e}")
        session.commit()
        print(f"Generated {preds_added} predictions for {today}")
        session.close()

    except Exception as e:
        print(f"Seed/predict error: {e}")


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
    <p>Check <a href="/api/health" style="color:#00e676">/api/health</a></p>
    </body></html>""", status_code=200)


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
            "lgbm_loaded": _lgbm_model is not None,
            "elo_loaded": _elo_ratings is not None,
        }
    except Exception as e:
        return {"status": "ok", "database": "error", "error": str(e)}


@app.get("/api/predictions/today")
def get_today_predictions(db: Session = Depends(get_db)):
    today = date.today()
    games_today = db.query(Game).filter(Game.game_date == today).all()

    if not games_today:
        return {"date": str(today), "games": [], "message": "No games found for today."}

    predictions = db.query(Prediction).join(Game).filter(Game.game_date == today).all()

    if not predictions:
        return {
            "date": str(today),
            "message": "Games loaded but predictions not yet generated.",
            "games": [{"game_id": g.game_id, "home_team": g.home_team, "away_team": g.away_team} for g in games_today],
        }

    result = []
    for p in predictions:
        game = db.query(Game).filter_by(game_id=p.game_id).first()
        result.append({
            "game_id": p.game_id,
            "home_team": game.home_team if game else "",
            "away_team": game.away_team if game else "",
            "predicted_margin": p.predicted_margin,
            "home_cover_prob": p.home_cover_prob,
            "edge": p.edge,
            "confidence": p.confidence_score,
            "recommended_bet": p.is_recommended_bet,
            "recommended_side": p.recommended_side,
            "suggested_units": p.suggested_units,
            "lgbm_margin": p.lgbm_margin,
            "elo_margin": p.elo_margin,
            "vegas_spread": p.vegas_spread,
        })
    return {"date": str(today), "games": result}


@app.get("/api/games/today")
def get_todays_games(db: Session = Depends(get_db)):
    today = date.today()
    games = db.query(Game).filter(Game.game_date == today).all()
    return {
        "date": str(today),
        "count": len(games),
        "games": [
            {"game_id": g.game_id, "home_team": g.home_team, "away_team": g.away_team,
             "status": g.status, "home_score": g.home_score, "away_score": g.away_score}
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
            SELECT COUNT(*) FILTER (WHERE is_recommended_bet = TRUE) as total_bets,
                   AVG(edge) FILTER (WHERE is_recommended_bet = TRUE) as avg_edge
            FROM predictions
        """)).fetchone()
        return {
            "total_bets": result[0] or 0,
            "avg_edge": float(result[1] or 0),
            "model_mae": round(_lgbm_model.get("mae"), 2) if _lgbm_model else None,
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/teams/elo")
def get_elo_rankings():
    if not _elo_ratings:
        return {"error": "ELO ratings not loaded"}
    rankings = sorted(_elo_ratings.items(), key=lambda x: x[1], reverse=True)
    return {
        "rankings": [
            {"rank": i+1, "team": team, "elo": round(elo, 1)}
            for i, (team, elo) in enumerate(rankings)
        ]
    }
