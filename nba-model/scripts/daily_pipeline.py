"""
Daily Prediction Pipeline
Runs at 10am ET after injury reports are released.
Ingests fresh data, generates predictions, and publishes to webapp.

Cron: 0 10 * * * /path/to/venv/bin/python /path/to/scripts/daily_pipeline.py
"""
import json
import sys
from pathlib import Path
from datetime import datetime
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.ingest import (
    fetch_todays_games, fetch_injuries, fetch_odds,
    fetch_team_stats, fetch_team_game_logs, fetch_player_stats,
    save_raw
)
from features.feature_engine import build_game_features
from models.ensemble import NBAEnsemble, GamePrediction

PREDICTIONS_DIR = Path(__file__).parent.parent / "predictions"
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

WEBAPP_PUBLIC = Path(__file__).parent.parent / "webapp" / "public"
WEBAPP_PUBLIC.mkdir(parents=True, exist_ok=True)


def run_daily_pipeline():
    """Execute the full daily prediction pipeline."""
    run_date = datetime.now().strftime("%Y-%m-%d")
    logger.info(f"=== Daily Pipeline: {run_date} ===")
    
    # ── 1. Fetch today's games ──────────────────────────────
    logger.info("Step 1: Fetching today's schedule...")
    todays_games = fetch_todays_games()
    if todays_games.empty:
        logger.info("No games today. Pipeline complete.")
        return
    logger.info(f"Found {len(todays_games)} games today.")
    
    # ── 2. Fetch fresh injury reports ──────────────────────
    logger.info("Step 2: Pulling injury reports...")
    injuries = fetch_injuries()
    logger.info(f"Injury report: {len(injuries)} players listed.")
    
    # ── 3. Fetch latest team/player stats ──────────────────
    logger.info("Step 3: Updating team & player stats...")
    current_season = "2024-25"
    team_stats = fetch_team_stats(current_season)
    game_logs = fetch_team_game_logs(current_season)
    player_stats = fetch_player_stats(current_season)
    
    # ── 4. Fetch Vegas odds ─────────────────────────────────
    logger.info("Step 4: Fetching Vegas odds & line movement...")
    odds_data = fetch_odds()
    
    # ── 5. Build features ──────────────────────────────────
    logger.info("Step 5: Engineering features...")
    features = build_game_features(game_logs, team_stats, player_stats, injuries, odds_data)
    
    # ── 6. Load model & generate predictions ───────────────
    logger.info("Step 6: Generating model predictions...")
    try:
        model = NBAEnsemble()
        model.load()
    except Exception as e:
        logger.error(f"Could not load model: {e}. Run training/train_all.py first.")
        return
    
    predictions = []
    for _, game_row in todays_games.iterrows():
        game_id = str(game_row.get("GAME_ID", ""))
        home_team = str(game_row.get("HOME_TEAM_ABBREVIATION", ""))
        away_team = str(game_row.get("VISITOR_TEAM_ABBREVIATION", ""))
        
        # Get Vegas spread for this game
        vegas_spread = get_vegas_spread(home_team, away_team, odds_data)
        
        # Find game features
        game_features_row = features[features["GAME_ID"] == game_id]
        if game_features_row.empty:
            logger.warning(f"No features for game {game_id} ({away_team} @ {home_team})")
            continue
        
        try:
            pred = model.predict_game(
                game_features=game_features_row.iloc[0],
                vegas_spread=vegas_spread,
                game_id=game_id,
                home_team=home_team,
                away_team=away_team,
                game_date=run_date,
            )
            predictions.append(pred.to_dict())
        except Exception as e:
            logger.error(f"Prediction failed for {game_id}: {e}")
    
    # ── 7. Save predictions ────────────────────────────────
    logger.info(f"Step 7: Saving {len(predictions)} predictions...")
    out_path = PREDICTIONS_DIR / f"predictions_{run_date}.json"
    json.dump(predictions, open(out_path, "w"), indent=2)
    
    # Also write latest.json for the webapp
    latest_path = WEBAPP_PUBLIC / "predictions_latest.json"
    json.dump({
        "date": run_date,
        "generated_at": datetime.now().isoformat(),
        "games": predictions,
    }, open(latest_path, "w"), indent=2)
    
    # ── 8. Log summary ─────────────────────────────────────
    value_bets = [p for p in predictions if p.get("bet_flag")]
    logger.info(f"=== Pipeline Complete ===")
    logger.info(f"  Total games: {len(predictions)}")
    logger.info(f"  Value bets: {len(value_bets)}")
    for bet in value_bets:
        logger.info(
            f"  ★ {bet['away_team']} @ {bet['home_team']} | "
            f"Model: {bet['model_spread']:+.1f} | "
            f"Vegas: {bet['vegas_spread']:+.1f} | "
            f"Edge: {bet['edge']:+.1f} | "
            f"{bet['suggested_bet']}"
        )


def get_vegas_spread(home_team: str, away_team: str, odds_data: list) -> float:
    """Look up Vegas spread for a specific game."""
    # NBA team name → abbreviation mapping
    abbrev_to_name = {
        "LAL": "Los Angeles Lakers", "BOS": "Boston Celtics", "GSW": "Golden State Warriors",
        "MIA": "Miami Heat", "DEN": "Denver Nuggets", "PHX": "Phoenix Suns",
        "MIL": "Milwaukee Bucks", "PHI": "Philadelphia 76ers", "NYK": "New York Knicks",
        "BKN": "Brooklyn Nets", "LAC": "LA Clippers", "DAL": "Dallas Mavericks",
        "MEM": "Memphis Grizzlies", "SAC": "Sacramento Kings", "MIN": "Minnesota Timberwolves",
        "NOP": "New Orleans Pelicans", "ATL": "Atlanta Hawks", "CHI": "Chicago Bulls",
        "CLE": "Cleveland Cavaliers", "TOR": "Toronto Raptors", "ORL": "Orlando Magic",
        "IND": "Indiana Pacers", "WAS": "Washington Wizards", "CHA": "Charlotte Hornets",
        "DET": "Detroit Pistons", "SAS": "San Antonio Spurs", "OKC": "Oklahoma City Thunder",
        "HOU": "Houston Rockets", "POR": "Portland Trail Blazers", "UTA": "Utah Jazz",
    }
    
    home_name = abbrev_to_name.get(home_team, home_team)
    
    for game in odds_data:
        if home_name.lower() in game.get("home_team", "").lower():
            for bm in game.get("bookmakers", []):
                for market in bm.get("markets", []):
                    if market["type"] == "spreads":
                        for outcome in market["outcomes"]:
                            if home_name.lower() in outcome.get("name", "").lower():
                                return float(outcome.get("point", 0))
    return 0.0  # Default if not found


if __name__ == "__main__":
    run_daily_pipeline()
