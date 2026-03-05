"""
Daily Prediction Generator + FastAPI Backend
Generates picks for today's games and serves them via REST API.
"""

import os
import json
from datetime import date, datetime, timedelta
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

from data.database import get_session, Game, Team, BettingLine, Prediction, ModelPerformance
from features.feature_engineering import NBAFeatureBuilder
from training.ensemble import NBAEnsemble, generate_todays_picks
from training.elo_model import ELOSystem


# =============================================================================
# FASTAPI APP
# =============================================================================

app = FastAPI(
    title="NBA Betting Model API",
    description="Quantitative NBA ATS prediction system",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class TeamInfo(BaseModel):
    id: str
    name: str
    elo: Optional[float]
    season_net_rtg: Optional[float]
    win_pct: Optional[float]


class GamePrediction(BaseModel):
    game_id: str
    game_date: str
    home_team: str
    away_team: str
    home_team_full: str
    away_team_full: str

    # Vegas
    vegas_spread: float
    vegas_total: Optional[float]

    # Model
    predicted_margin: float
    predicted_total: Optional[float]
    lgbm_margin: float
    lstm_margin: float
    elo_margin: float

    # Probabilities
    home_cover_prob: float
    away_cover_prob: float
    confidence: float

    # Edge
    edge: float
    edge_pct: float
    is_recommended: bool
    recommended_side: str
    suggested_units: float

    # Context
    home_injury_pts_lost: Optional[float]
    away_injury_pts_lost: Optional[float]
    home_rest_days: Optional[int]
    away_rest_days: Optional[int]


class ModelStats(BaseModel):
    total_bets: int
    wins: int
    losses: int
    pushes: int
    ats_win_rate: float
    roi: float
    avg_edge: float
    avg_clv: float
    season: str


class DailyPicksResponse(BaseModel):
    date: str
    games: List[GamePrediction]
    top_picks: List[GamePrediction]
    model_version: str
    generated_at: str


# =============================================================================
# PREDICTION GENERATOR
# =============================================================================

class DailyPredictor:
    """Generates predictions for today's slate of games."""

    def __init__(self):
        self.session = get_session()
        self.builder = NBAFeatureBuilder(self.session)
        self.ensemble = NBAEnsemble()
        self._models_loaded = False

    def load_models(self) -> None:
        """Load all trained models."""
        try:
            self.ensemble.load_models()
            ensemble_path = "models/saved/ensemble.pkl"
            if os.path.exists(ensemble_path):
                saved = NBAEnsemble.load(ensemble_path)
                self.ensemble.weights = saved.weights
                self.ensemble.meta_model = saved.meta_model
            self._models_loaded = True
            logger.info("✅ All models loaded.")
        except Exception as e:
            logger.error(f"Model loading failed: {e}")

    def get_todays_games(self, target_date: date = None) -> List[Game]:
        """Get all scheduled games for target date."""
        if target_date is None:
            target_date = date.today()

        games = (
            self.session.query(Game)
            .filter(Game.game_date == target_date)
            .all()
        )
        return games

    def generate_predictions(self, target_date: date = None) -> List[Dict]:
        """Generate predictions for all games on a given date."""
        if not self._models_loaded:
            self.load_models()

        if target_date is None:
            target_date = date.today()

        games = self.get_todays_games(target_date)
        if not games:
            logger.info(f"No games found for {target_date}")
            return []

        logger.info(f"Generating predictions for {len(games)} games on {target_date}...")
        predictions = []

        for game in games:
            try:
                features = self.builder.build_game_features(game)
                if not features:
                    logger.warning(f"Insufficient data for {game.game_id}")
                    continue

                features_row = pd.Series(features)
                pred = self.ensemble.predict_single_game(
                    features_row,
                    home_id=game.home_team_id,
                    away_id=game.away_team_id,
                )

                # Enrich with team names
                home_team = self.session.query(Team).filter_by(team_id=game.home_team_id).first()
                away_team = self.session.query(Team).filter_by(team_id=game.away_team_id).first()

                result = {
                    "game_id": game.game_id,
                    "game_date": str(game.game_date),
                    "home_team": game.home_team_id,
                    "away_team": game.away_team_id,
                    "home_team_full": home_team.full_name if home_team else game.home_team_id,
                    "away_team_full": away_team.full_name if away_team else game.away_team_id,
                    **pred,
                    "home_rest_days": features.get("home_rest_days"),
                    "away_rest_days": features.get("away_rest_days"),
                    "home_injury_pts_lost": features.get("home_injury_pts_lost", 0),
                    "away_injury_pts_lost": features.get("away_injury_pts_lost", 0),
                    "home_b2b": features.get("home_b2b", False),
                    "away_b2b": features.get("away_b2b", False),
                    "vegas_total": features.get("vegas_total"),
                }

                predictions.append(result)

                # Save to DB
                self._save_prediction(game.game_id, pred)

            except Exception as e:
                logger.error(f"Prediction failed for {game.game_id}: {e}")

        logger.info(f"✅ Generated {len(predictions)} predictions.")
        return predictions

    def _save_prediction(self, game_id: str, pred: Dict) -> None:
        """Save prediction to database."""
        try:
            existing = self.session.query(Prediction).filter_by(game_id=game_id).first()
            if existing:
                for key, val in pred.items():
                    if hasattr(existing, key):
                        setattr(existing, key, val)
            else:
                prediction = Prediction(
                    game_id=game_id,
                    model_version=self.ensemble.version,
                    predicted_margin=pred.get("predicted_margin"),
                    home_cover_prob=pred.get("home_cover_prob"),
                    away_cover_prob=pred.get("away_cover_prob"),
                    confidence_score=pred.get("confidence"),
                    lgbm_margin=pred.get("lgbm_margin"),
                    lstm_margin=pred.get("lstm_margin"),
                    elo_margin=pred.get("elo_margin"),
                    vegas_spread=pred.get("vegas_spread"),
                    edge=pred.get("edge"),
                    edge_pct=pred.get("edge_pct"),
                    is_recommended_bet=pred.get("is_recommended", False),
                    recommended_side=pred.get("recommended_side", "none"),
                    kelly_fraction=pred.get("kelly_fraction"),
                    suggested_units=pred.get("suggested_units"),
                    ensemble_weights=pred.get("ensemble_weights"),
                )
                self.session.add(prediction)
            self.session.commit()
        except Exception as e:
            logger.error(f"Failed to save prediction: {e}")
            self.session.rollback()


# =============================================================================
# API ROUTES
# =============================================================================

predictor = DailyPredictor()


@app.on_event("startup")
async def startup():
    predictor.load_models()


@app.get("/api/health")
def health_check():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.get("/api/picks/today", response_model=DailyPicksResponse)
def get_todays_picks():
    """Get predictions for today's games."""
    today = date.today()
    predictions = predictor.generate_predictions(today)

    if not predictions:
        # Try tomorrow (afternoon before evening games)
        tomorrow = today + timedelta(days=1)
        predictions = predictor.generate_predictions(tomorrow)

    top_picks = [p for p in predictions if p.get("is_recommended")]
    top_picks = sorted(top_picks, key=lambda x: abs(x.get("edge", 0)), reverse=True)

    return DailyPicksResponse(
        date=str(today),
        games=[GamePrediction(**_sanitize(p)) for p in predictions],
        top_picks=[GamePrediction(**_sanitize(p)) for p in top_picks],
        model_version=predictor.ensemble.version,
        generated_at=datetime.utcnow().isoformat(),
    )


@app.get("/api/picks/date/{game_date}")
def get_picks_by_date(game_date: str):
    """Get predictions for a specific date (YYYY-MM-DD)."""
    try:
        target = date.fromisoformat(game_date)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.")

    predictions = predictor.generate_predictions(target)
    return {"date": game_date, "games": predictions, "count": len(predictions)}


@app.get("/api/game/{game_id}")
def get_game_prediction(game_id: str):
    """Get detailed prediction and analysis for a single game."""
    session = predictor.session

    game = session.query(Game).filter_by(game_id=game_id).first()
    if not game:
        raise HTTPException(status_code=404, detail=f"Game {game_id} not found")

    prediction = session.query(Prediction).filter_by(game_id=game_id).first()
    if not prediction:
        # Generate on the fly
        features = predictor.builder.build_game_features(game)
        if features:
            pred = predictor.ensemble.predict_single_game(
                pd.Series(features), game.home_team_id, game.away_team_id
            )
        else:
            raise HTTPException(status_code=404, detail="Insufficient data for prediction")
    else:
        pred = {
            "predicted_margin": prediction.predicted_margin,
            "home_cover_prob": prediction.home_cover_prob,
            "edge": prediction.edge,
            "is_recommended": prediction.is_recommended_bet,
        }

    # Get betting lines
    line = session.query(BettingLine).filter_by(
        game_id=game_id, sportsbook="consensus"
    ).first()

    return {
        "game_id": game_id,
        "game_date": str(game.game_date),
        "home_team": game.home_team_id,
        "away_team": game.away_team_id,
        "status": game.status,
        "prediction": pred,
        "line": {
            "spread": line.spread_current if line else None,
            "total": line.total_current if line else None,
            "movement": line.line_movement if line else None,
        } if line else None,
        "result": {
            "home_score": game.home_score,
            "away_score": game.away_score,
            "home_margin": game.home_margin,
        } if game.status == "final" else None,
    }


@app.get("/api/model/performance")
def get_model_performance(
    season: Optional[str] = Query(None),
    min_edge: float = Query(2.5),
):
    """Get historical model performance stats."""
    session = predictor.session

    query = session.query(
        Prediction, Game
    ).join(Game, Prediction.game_id == Game.game_id).filter(
        Game.status == "final",
        Prediction.predicted_margin.isnot(None),
    )

    if season:
        query = query.filter(Game.season == season)

    results = query.all()

    if not results:
        return {"error": "No results found"}

    total = len(results)
    bets = [(p, g) for p, g in results if abs(p.edge or 0) >= min_edge]
    wins = sum(1 for p, g in bets if p.bet_won is True)
    losses = sum(1 for p, g in bets if p.bet_won is False)

    return {
        "total_predictions": total,
        "total_bets": len(bets),
        "wins": wins,
        "losses": losses,
        "ats_win_rate": wins / max(wins + losses, 1),
        "min_edge_used": min_edge,
        "season": season or "all",
    }


@app.get("/api/teams/elo")
def get_elo_rankings():
    """Get current ELO rankings for all teams."""
    from data.database import ELORating
    session = predictor.session

    latest_ratings = (
        session.query(ELORating)
        .order_by(ELORating.as_of_date.desc())
        .limit(30)
        .all()
    )

    # Deduplicate by team
    seen = set()
    rankings = []
    for r in latest_ratings:
        if r.team_id not in seen:
            seen.add(r.team_id)
            team = session.query(Team).filter_by(team_id=r.team_id).first()
            rankings.append({
                "team_id": r.team_id,
                "team_name": team.full_name if team else r.team_id,
                "elo": round(r.elo, 1),
                "elo_off": round(r.elo_off, 1),
                "elo_def": round(r.elo_def, 1),
                "as_of": str(r.as_of_date),
            })

    return sorted(rankings, key=lambda x: x["elo"], reverse=True)


@app.get("/api/standings")
def get_standings():
    """Team standings with model metrics."""
    session = predictor.session
    teams = session.query(Team).all()

    standings = []
    for team in teams:
        standings.append({
            "team_id": team.team_id,
            "team_name": team.full_name,
            "conference": team.conference,
        })

    return standings


def _sanitize(d: Dict) -> Dict:
    """Ensure all values are JSON-serializable."""
    result = {}
    for k, v in d.items():
        if isinstance(v, (np.float32, np.float64)):
            result[k] = float(v)
        elif isinstance(v, (np.int32, np.int64)):
            result[k] = int(v)
        elif isinstance(v, bool) or isinstance(v, (int, float, str)) or v is None:
            result[k] = v
        else:
            result[k] = str(v)
    return result


# =============================================================================
# DAILY PIPELINE RUNNER (called by cron)
# =============================================================================

def run_daily_predictions(output_dir: str = "predictions/output") -> str:
    """
    Main entry point for daily cron job.
    Generates predictions and saves to CSV.
    """
    logger.info("🏀 Running daily NBA prediction pipeline...")

    os.makedirs(output_dir, exist_ok=True)
    today = date.today()

    p = DailyPredictor()
    p.load_models()

    predictions = p.generate_predictions(today)
    if not predictions:
        logger.info("No games today or insufficient data.")
        return ""

    df = pd.DataFrame(predictions)
    output_path = os.path.join(output_dir, f"picks_{today}.csv")
    df.to_csv(output_path, index=False)

    # Summary
    recommended = [p for p in predictions if p.get("is_recommended")]
    logger.info(f"\n{'='*50}")
    logger.info(f"📅 {today} — {len(predictions)} games, {len(recommended)} recommended bets")
    for pick in recommended:
        side = pick.get("recommended_side", "?").upper()
        team = pick.get("home_team") if side == "HOME" else pick.get("away_team")
        edge = pick.get("edge", 0)
        units = pick.get("suggested_units", 1)
        logger.info(f"  ✅ {team} ({side}) | Edge: {edge:+.1f} | {units}u")
    logger.info(f"{'='*50}\n")

    p.session.close()
    return output_path


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
