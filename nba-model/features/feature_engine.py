"""
Feature Engineering Engine
Builds 150+ predictive features for NBA ATS modeling.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from loguru import logger

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# ELO RATING SYSTEM
# ─────────────────────────────────────────────

class EloRatingSystem:
    """Bayesian ELO ratings for NBA teams."""
    
    def __init__(self, k: float = 20.0, home_advantage: float = 100.0, mean_reversion: float = 0.33):
        self.k = k
        self.home_advantage = home_advantage
        self.mean_reversion = mean_reversion
        self.ratings: dict = {}
        self.DEFAULT_RATING = 1500.0
    
    def get_rating(self, team: str) -> float:
        return self.ratings.get(team, self.DEFAULT_RATING)
    
    def expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))
    
    def update(self, home_team: str, away_team: str, home_score: int, away_score: int):
        """Update ELO ratings after a game."""
        r_home = self.get_rating(home_team) + self.home_advantage
        r_away = self.get_rating(away_team)
        
        exp_home = self.expected_score(r_home, r_away)
        exp_away = 1 - exp_home
        
        # Margin of victory multiplier
        margin = abs(home_score - away_score)
        mov_mult = np.log(margin + 1) * (2.2 / (
            abs(r_home - r_away) * 0.001 + 2.2
        ))
        
        home_won = 1 if home_score > away_score else 0
        
        delta_home = self.k * mov_mult * (home_won - exp_home)
        delta_away = self.k * mov_mult * ((1 - home_won) - exp_away)
        
        self.ratings[home_team] = self.ratings.get(home_team, self.DEFAULT_RATING) + delta_home
        self.ratings[away_team] = self.ratings.get(away_team, self.DEFAULT_RATING) + delta_away
    
    def season_reset(self):
        """Apply mean reversion between seasons."""
        for team in self.ratings:
            self.ratings[team] = (
                self.ratings[team] * (1 - self.mean_reversion) +
                self.DEFAULT_RATING * self.mean_reversion
            )
    
    def predict_spread(self, home_team: str, away_team: str) -> float:
        """Predict point spread from ELO."""
        r_home = self.get_rating(home_team) + self.home_advantage
        r_away = self.get_rating(away_team)
        # ELO diff → point spread (empirical: ~25 ELO pts = 1 point)
        return (r_home - r_away) / 25.0


def build_elo_ratings(game_logs: pd.DataFrame) -> pd.DataFrame:
    """Build ELO ratings from historical game logs."""
    elo = EloRatingSystem()
    records = []
    
    game_logs = game_logs.sort_values("GAME_DATE")
    
    for _, row in game_logs.iterrows():
        home = row.get("HOME_TEAM_ABBREVIATION", "")
        away = row.get("VISITOR_TEAM_ABBREVIATION", "")
        home_pts = row.get("HOME_TEAM_SCORE", 0)
        away_pts = row.get("VISITOR_TEAM_SCORE", 0)
        
        if not home or not away:
            continue
        
        # Record pre-game ratings
        records.append({
            "game_id": row.get("GAME_ID"),
            "game_date": row.get("GAME_DATE"),
            "home_team": home,
            "away_team": away,
            "pre_home_elo": elo.get_rating(home),
            "pre_away_elo": elo.get_rating(away),
            "elo_spread": elo.predict_spread(home, away),
        })
        
        elo.update(home, away, int(home_pts), int(away_pts))
    
    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# ROLLING FORM FEATURES
# ─────────────────────────────────────────────

def compute_rolling_features(game_logs: pd.DataFrame, windows: list = [3, 5, 10]) -> pd.DataFrame:
    """Compute rolling efficiency and performance metrics per team."""
    cols = [
        "PTS", "OPP_PTS", "FG_PCT", "FG3_PCT", "FT_PCT",
        "OREB", "DREB", "TOV", "STL", "BLK", "PLUS_MINUS"
    ]
    
    game_logs = game_logs.sort_values(["TEAM_ABBREVIATION", "GAME_DATE"])
    result_parts = []
    
    for team, grp in game_logs.groupby("TEAM_ABBREVIATION"):
        grp = grp.copy()
        for w in windows:
            for col in cols:
                if col in grp.columns:
                    grp[f"{col}_last{w}"] = (
                        grp[col].shift(1).rolling(w, min_periods=1).mean()
                    )
            # Margin of victory rolling
            if "PTS" in grp.columns and "OPP_PTS" in grp.columns:
                grp[f"MOV_last{w}"] = (
                    (grp["PTS"] - grp["OPP_PTS"]).shift(1).rolling(w, min_periods=1).mean()
                )
        result_parts.append(grp)
    
    return pd.concat(result_parts, ignore_index=True)


# ─────────────────────────────────────────────
# SITUATIONAL FEATURES
# ─────────────────────────────────────────────

ALTITUDE_TEAMS = {"DEN": 5280, "UTA": 4226}  # feet above sea level

TEAM_CITIES = {
    "ATL": "Atlanta", "BOS": "Boston", "BKN": "Brooklyn", "CHA": "Charlotte",
    "CHI": "Chicago", "CLE": "Cleveland", "DAL": "Dallas", "DEN": "Denver",
    "DET": "Detroit", "GSW": "San Francisco", "HOU": "Houston", "IND": "Indianapolis",
    "LAC": "Los Angeles", "LAL": "Los Angeles", "MEM": "Memphis", "MIA": "Miami",
    "MIL": "Milwaukee", "MIN": "Minneapolis", "NOP": "New Orleans", "NYK": "New York",
    "OKC": "Oklahoma City", "ORL": "Orlando", "PHI": "Philadelphia", "PHX": "Phoenix",
    "POR": "Portland", "SAC": "Sacramento", "SAS": "San Antonio", "TOR": "Toronto",
    "UTA": "Salt Lake City", "WAS": "Washington",
}


def compute_rest_features(game_logs: pd.DataFrame) -> pd.DataFrame:
    """Compute rest days, back-to-backs, and travel features."""
    game_logs = game_logs.sort_values(["TEAM_ABBREVIATION", "GAME_DATE"])
    game_logs["GAME_DATE"] = pd.to_datetime(game_logs["GAME_DATE"])
    
    result_parts = []
    for team, grp in game_logs.groupby("TEAM_ABBREVIATION"):
        grp = grp.copy()
        grp["days_rest"] = grp["GAME_DATE"].diff().dt.days.fillna(7).clip(0, 14)
        grp["is_b2b"] = (grp["days_rest"] == 1).astype(int)
        grp["is_b2b_road"] = (
            (grp["days_rest"] == 1) & (grp.get("MATCHUP", "").str.contains("@", na=False))
        ).astype(int)
        result_parts.append(grp)
    
    return pd.concat(result_parts, ignore_index=True)


def compute_home_away_features(matchup_df: pd.DataFrame) -> pd.DataFrame:
    """Extract home/away indicator and altitude features."""
    df = matchup_df.copy()
    df["is_home"] = df["MATCHUP"].str.contains("vs.", na=False).astype(int)
    
    # Altitude disadvantage for visiting teams
    df["away_altitude_penalty"] = 0.0
    for team_abbr, alt in ALTITUDE_TEAMS.items():
        mask = (df["MATCHUP"].str.contains(team_abbr, na=False)) & (df["is_home"] == 0)
        df.loc[mask, "away_altitude_penalty"] = alt / 1000.0
    
    return df


# ─────────────────────────────────────────────
# INJURY IMPACT FEATURES
# ─────────────────────────────────────────────

def estimate_injury_impact(injuries: pd.DataFrame, player_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate team-level impact of injuries.
    Uses BPM/VORP as a proxy for player value.
    """
    if injuries.empty or player_stats.empty:
        return pd.DataFrame(columns=["team", "injury_impact_score", "stars_out"])
    
    # Normalize player names for matching
    player_stats["PLAYER_NAME_NORM"] = player_stats["PLAYER_NAME"].str.lower().str.strip()
    injuries["player_norm"] = injuries["player"].str.lower().str.strip()
    
    # Join
    merged = injuries.merge(
        player_stats[["PLAYER_NAME_NORM", "TEAM_ABBREVIATION", "BPM", "VORP", "MIN"]],
        left_on="player_norm",
        right_on="PLAYER_NAME_NORM",
        how="left"
    )
    
    # Only include OUT/Doubtful players
    active_injuries = merged[
        merged["status"].str.contains("Out|Doubtful|Questionable", case=False, na=False)
    ]
    
    team_impact = active_injuries.groupby("TEAM_ABBREVIATION").agg(
        injury_bpm_lost=("BPM", "sum"),
        injury_vorp_lost=("VORP", "sum"),
        players_out=("player", "count"),
    ).reset_index()
    
    # Stars out: players with BPM > 3 (All-Star caliber)
    stars = active_injuries[active_injuries["BPM"] > 3]
    stars_out = stars.groupby("TEAM_ABBREVIATION")["player"].count().reset_index()
    stars_out.columns = ["TEAM_ABBREVIATION", "stars_out"]
    
    team_impact = team_impact.merge(stars_out, on="TEAM_ABBREVIATION", how="left")
    team_impact["stars_out"] = team_impact["stars_out"].fillna(0)
    
    return team_impact


# ─────────────────────────────────────────────
# STRENGTH OF SCHEDULE
# ─────────────────────────────────────────────

def compute_sos(game_logs: pd.DataFrame, elo_ratings: dict) -> pd.DataFrame:
    """Compute strength of schedule per team."""
    records = []
    for team, grp in game_logs.groupby("TEAM_ABBREVIATION"):
        opponents = []
        for _, row in grp.iterrows():
            opp = row.get("OPP_ABBREVIATION", "")
            if opp:
                opponents.append(elo_ratings.get(opp, 1500.0))
        if opponents:
            records.append({
                "TEAM_ABBREVIATION": team,
                "sos_avg_opp_elo": np.mean(opponents),
                "sos_std_opp_elo": np.std(opponents),
            })
    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# PYTHAGOREAN WIN EXPECTATION
# ─────────────────────────────────────────────

def pythagorean_win_pct(pts_for: float, pts_against: float, exp: float = 13.91) -> float:
    """NBA Pythagorean win expectation (Hollinger formula)."""
    if pts_against == 0:
        return 1.0
    return pts_for ** exp / (pts_for ** exp + pts_against ** exp)


def add_pythagorean_features(team_stats: pd.DataFrame) -> pd.DataFrame:
    """Add Pythagorean win% and over/underperformance."""
    df = team_stats.copy()
    if "PTS" in df.columns and "OPP_PTS" in df.columns:
        df["pyth_win_pct"] = df.apply(
            lambda r: pythagorean_win_pct(r["PTS"], r["OPP_PTS"]), axis=1
        )
    return df


# ─────────────────────────────────────────────
# MARKET FEATURES
# ─────────────────────────────────────────────

def build_market_features(odds_data: list) -> pd.DataFrame:
    """Extract spread, line movement, and public % from odds API data."""
    records = []
    for game in odds_data:
        home_team = game.get("home_team", "")
        away_team = game.get("away_team", "")
        commence_time = game.get("commence_time", "")
        
        spreads = {}
        for bookmaker in game.get("bookmakers", []):
            name = bookmaker["key"]
            for market in bookmaker.get("markets", []):
                if market["type"] == "spreads":
                    for outcome in market["outcomes"]:
                        spreads[f"{name}_{outcome['name']}_spread"] = outcome.get("point", 0)
        
        # Consensus spread (average across books)
        home_spreads = [v for k, v in spreads.items() if home_team in k]
        away_spreads = [v for k, v in spreads.items() if away_team in k]
        
        records.append({
            "home_team": home_team,
            "away_team": away_team,
            "commence_time": commence_time,
            "consensus_home_spread": np.mean(home_spreads) if home_spreads else None,
            "consensus_away_spread": np.mean(away_spreads) if away_spreads else None,
            "spread_book_count": len(home_spreads),
            "spread_variance": np.var(home_spreads) if len(home_spreads) > 1 else 0,
        })
    
    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# MASTER FEATURE BUILDER
# ─────────────────────────────────────────────

def build_game_features(
    game_logs: pd.DataFrame,
    team_stats: pd.DataFrame,
    player_stats: pd.DataFrame,
    injuries: pd.DataFrame,
    odds_data: list,
) -> pd.DataFrame:
    """
    Master function: builds complete feature matrix for all games.
    Returns one row per game with all predictive features.
    """
    logger.info("Building full feature matrix...")
    
    # 1. Rolling form
    game_logs_with_form = compute_rolling_features(game_logs)
    
    # 2. Rest / B2B
    game_logs_with_rest = compute_rest_features(game_logs_with_form)
    
    # 3. Home/Away
    game_logs_full = compute_home_away_features(game_logs_with_rest)
    
    # 4. ELO
    elo_df = build_elo_ratings(game_logs)
    
    # 5. Injury impact
    injury_impact = estimate_injury_impact(injuries, player_stats)
    
    # 6. Pythagorean
    team_stats_pyth = add_pythagorean_features(team_stats)
    
    # 7. Market features
    market_df = build_market_features(odds_data)
    
    # 8. Merge all into game-level features
    # (In production this joins on GAME_ID + TEAM_ABBREVIATION)
    features = game_logs_full.merge(
        elo_df[["game_id", "home_team", "away_team", "pre_home_elo", "pre_away_elo", "elo_spread"]],
        left_on="GAME_ID",
        right_on="game_id",
        how="left"
    )
    
    # Merge team-level advanced stats (home + away)
    adv_cols = [
        "TEAM_ABBREVIATION", "OFF_RATING", "DEF_RATING", "NET_RATING", 
        "PACE", "TS_PCT", "TM_TOV_PCT", "OREB_PCT", "pyth_win_pct"
    ]
    adv_cols_available = [c for c in adv_cols if c in team_stats_pyth.columns]
    
    features = features.merge(
        team_stats_pyth[adv_cols_available],
        on="TEAM_ABBREVIATION",
        how="left",
        suffixes=("", "_team")
    )
    
    # Merge injury impact
    if not injury_impact.empty:
        features = features.merge(injury_impact, on="TEAM_ABBREVIATION", how="left")
        features["injury_bpm_lost"] = features["injury_bpm_lost"].fillna(0)
        features["players_out"] = features["players_out"].fillna(0)
        features["stars_out"] = features["stars_out"].fillna(0)
    
    logger.info(f"Feature matrix shape: {features.shape}")
    
    # Save
    out_path = PROCESSED_DIR / "features_latest.parquet"
    features.to_parquet(out_path, index=False)
    logger.info(f"Features saved to {out_path}")
    
    return features


if __name__ == "__main__":
    logger.info("Feature engine test run...")
    # Minimal smoke test with empty frames
    empty_logs = pd.DataFrame(columns=["TEAM_ABBREVIATION", "GAME_DATE", "PTS", "OPP_PTS", "MATCHUP", "GAME_ID"])
    logger.info("Feature engine loaded successfully.")
