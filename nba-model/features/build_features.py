"""
Feature build script. Run after ingest.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.ingest import (
    fetch_team_stats, fetch_team_game_logs, 
    fetch_player_stats, fetch_injuries, fetch_odds
)
from features.feature_engine import build_game_features
from loguru import logger

if __name__ == "__main__":
    logger.info("Building feature matrix from latest data...")
    season = "2024-25"
    
    game_logs = fetch_team_game_logs(season)
    team_stats = fetch_team_stats(season)
    player_stats = fetch_player_stats(season)
    injuries = fetch_injuries()
    odds = fetch_odds()
    
    features = build_game_features(game_logs, team_stats, player_stats, injuries, odds)
    logger.info(f"Feature matrix built: {features.shape}")
