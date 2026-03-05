"""
Motivational Modeling Module
==============================
Context matters enormously in NBA betting. A team 2 games back of a playoff
spot on March 15th plays entirely differently than a team with a locked seed
resting their stars.

This module models:
1. Playoff seeding implications (stakes of the game)
2. Load management detection (resting stars with no injury listed)
3. Revenge games (team lost to opponent by 20+ last meeting)
4. Emotional spots (back-to-back after emotional win/loss)
5. Schedule density (4 games in 6 nights)
6. Season series implications (first/second/rubber match)
7. "Looking ahead" spots (inferior opponent before marquee game)

These are NOT captured by efficiency stats. They're contextual edges.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional
from loguru import logger


# ── CONSTANTS ────────────────────────────────────────────────────────────────

# NBA playoff seeding: top 6 + 2 play-in spots per conference
PLAY_IN_POSITIONS = (7, 8, 9, 10)
PLAYOFF_POSITIONS = range(1, 7)

# Load management risk: team's star has high minutes + tough schedule + B2B
LOAD_MANAGEMENT_MINUTES_THRESHOLD = 36.0  # MPG over last 10 games
LOAD_MANAGEMENT_AGE_THRESHOLD = 32        # Stars over this age more likely to rest

# Revenge game threshold
REVENGE_MARGIN_THRESHOLD = 15  # Lost by this much to trigger revenge flag

# Emotional letdown: big win followed by inferior opponent
EMOTIONAL_LETDOWN_MOV_THRESHOLD = 20  # Won by 20+ → possible letdown next game

# Schedule density: games in N days
DENSITY_WINDOW_DAYS = 7
DENSITY_GAME_THRESHOLD = 4  # 4+ games in 7 days = fatiguing stretch


# ── STANDINGS PARSER ──────────────────────────────────────────────────────────

def parse_current_standings(standings_data: list[dict]) -> pd.DataFrame:
    """
    Parse NBA standings into a DataFrame with playoff implications.
    
    standings_data: from NBA Stats API leaguestandings endpoint
    """
    records = []
    for team in standings_data:
        conf = team.get("Conference", "")
        wins = int(team.get("WINS", 0))
        losses = int(team.get("LOSSES", 0))
        games_back = float(team.get("ConferenceGamesBack", 0))
        conf_rank = int(team.get("PlayoffRank", 99))
        team_abbr = team.get("TeamAbbreviation", "")
        games_remaining = int(team.get("GamesRemaining", 0))

        in_playoffs = conf_rank <= 6
        in_play_in = conf_rank in PLAY_IN_POSITIONS
        eliminated = conf_rank > 10 or (games_back > games_remaining and conf_rank > 10)
        clinched = team.get("clinch_indicator", "") in ("x", "y", "z", "e")

        records.append({
            "team": team_abbr,
            "conference": conf,
            "wins": wins,
            "losses": losses,
            "win_pct": wins / max(wins + losses, 1),
            "conf_rank": conf_rank,
            "games_back": games_back,
            "games_remaining": games_remaining,
            "in_playoffs": in_playoffs,
            "in_play_in": in_play_in,
            "eliminated": eliminated,
            "clinched": clinched,
        })

    return pd.DataFrame(records)


def compute_seeding_stakes(
    team: str,
    standings: pd.DataFrame,
    opponent: str,
) -> dict:
    """
    Compute the playoff seeding stakes for this specific matchup.
    
    High stakes = team is fighting for a seed change.
    Low stakes = team is either comfortably seeded or eliminated.
    """
    if standings.empty:
        return {"seeding_stakes": 0.5, "stakes_category": "unknown"}

    team_row = standings[standings["team"] == team]
    opp_row = standings[standings["team"] == opponent]

    if team_row.empty:
        return {"seeding_stakes": 0.5, "stakes_category": "unknown"}

    t = team_row.iloc[0]
    games_remaining = t.get("games_remaining", 20)
    conf_rank = t.get("conf_rank", 8)
    games_back = t.get("games_back", 5)
    clinched = t.get("clinched", False)
    eliminated = t.get("eliminated", False)

    # Base stakes score
    if eliminated:
        stakes_score = 0.1
        category = "eliminated"
    elif clinched:
        stakes_score = 0.2
        category = "clinched_resting"
    elif t.get("in_play_in") and games_remaining <= 10:
        stakes_score = 0.95
        category = "play_in_bubble"
    elif conf_rank <= 6 and games_back <= 1.5 and games_remaining <= 15:
        stakes_score = 0.85
        category = "seeding_battle"
    elif conf_rank == 6 and games_remaining <= 10:
        stakes_score = 0.80
        category = "last_playoff_seed"
    elif conf_rank <= 3 and clinched:
        stakes_score = 0.30
        category = "top_seed_locked"
    elif games_back > games_remaining:
        stakes_score = 0.15
        category = "mathematically_eliminated"
    else:
        stakes_score = 0.50
        category = "mid_season"

    # Adjustment: is opponent in same conference fighting for same seed?
    if not opp_row.empty:
        opp = opp_row.iloc[0]
        if (t.get("conference") == opp.get("conference") and
                abs(t.get("conf_rank", 99) - opp.get("conf_rank", 99)) <= 2):
            stakes_score = min(stakes_score * 1.2, 1.0)
            category += "_vs_rival_seed"

    return {
        "seeding_stakes": round(stakes_score, 3),
        "stakes_category": category,
        "conf_rank": int(conf_rank),
        "games_back": float(games_back),
        "games_remaining": int(games_remaining),
        "clinched": bool(clinched),
        "eliminated": bool(eliminated),
    }


# ── LOAD MANAGEMENT ──────────────────────────────────────────────────────────

def detect_load_management_risk(
    team: str,
    game_date: str,
    game_logs: pd.DataFrame,
    standings: pd.DataFrame,
    player_stats: pd.DataFrame,
) -> dict:
    """
    Detect if a team is likely to rest key players tonight (load management).
    
    Risk factors:
    - Star player has high recent minutes
    - Team is on a back-to-back or 3-in-4
    - Team's seed is locked / eliminated (no stakes)
    - Star player is 30+
    - Road game
    - Game is against a weak opponent before a tough game
    
    NOT the same as injury detection — this is purely strategic resting.
    """
    if game_logs.empty or standings.empty:
        return {"load_mgmt_risk": 0.0, "load_mgmt_players": []}

    team_games = game_logs[game_logs["TEAM_ABBREVIATION"] == team].copy()
    team_games["GAME_DATE"] = pd.to_datetime(team_games["GAME_DATE"])
    team_games = team_games.sort_values("GAME_DATE")

    game_dt = pd.to_datetime(game_date)

    # Check if this is a B2B
    recent = team_games[team_games["GAME_DATE"] < game_dt].tail(3)
    is_b2b = False
    games_in_4 = 0
    if not recent.empty:
        last_game = recent.iloc[-1]["GAME_DATE"]
        days_since = (game_dt - last_game).days
        is_b2b = days_since == 1
        last_4_days = team_games[team_games["GAME_DATE"] >= game_dt - timedelta(days=4)]
        games_in_4 = len(last_4_days)

    # Check team's seeding stakes
    team_standings = standings[standings["team"] == team]
    low_stakes = False
    if not team_standings.empty:
        row = team_standings.iloc[0]
        low_stakes = row.get("clinched", False) or row.get("eliminated", False)

    # Identify players at load management risk
    at_risk_players = []
    if not player_stats.empty:
        team_ps = player_stats[player_stats.get("TEAM_ABBREVIATION", pd.Series()) == team]
        if "TEAM_ABBREVIATION" in player_stats.columns:
            team_ps = player_stats[player_stats["TEAM_ABBREVIATION"] == team]
            stars = team_ps[
                (team_ps.get("MIN", 0) >= LOAD_MANAGEMENT_MINUTES_THRESHOLD) &
                (team_ps.get("BPM", 0) >= 3.0)
            ]
            for _, p in stars.iterrows():
                at_risk_players.append(p.get("PLAYER_NAME", ""))

    # Compute risk score
    risk_score = 0.0
    if is_b2b:
        risk_score += 0.35
    if games_in_4 >= 3:
        risk_score += 0.20
    if low_stakes:
        risk_score += 0.30
    if at_risk_players:
        risk_score += 0.15 * min(len(at_risk_players), 2)

    risk_score = min(risk_score, 1.0)

    return {
        "load_mgmt_risk": round(risk_score, 3),
        "load_mgmt_is_b2b": int(is_b2b),
        "load_mgmt_games_in_4": games_in_4,
        "load_mgmt_low_stakes": int(low_stakes),
        "load_mgmt_players_at_risk": len(at_risk_players),
    }


# ── REVENGE GAME ──────────────────────────────────────────────────────────────

def detect_revenge_game(
    team: str,
    opponent: str,
    game_logs: pd.DataFrame,
    lookback_games: int = 5,
) -> dict:
    """
    Detect if this is a revenge game.
    
    Revenge spots are real but often OVERPRICED by the public.
    The key is whether it's a genuine revenge spot vs. public narrative.
    """
    features = {
        "revenge_flag": 0,
        "revenge_margin": 0.0,
        "revenge_win_streak_vs_opp": 0,
        "series_record_advantage": 0,
    }

    if game_logs.empty:
        return features

    team_games = game_logs[game_logs["TEAM_ABBREVIATION"] == team].copy()
    if "OPP_ABBREVIATION" not in team_games.columns:
        return features

    vs_opp = team_games[team_games["OPP_ABBREVIATION"] == opponent].tail(lookback_games)

    if vs_opp.empty:
        return features

    # Most recent matchup
    last_game = vs_opp.iloc[-1]
    if "PLUS_MINUS" in last_game:
        last_margin = float(last_game["PLUS_MINUS"])
        # Lost badly in last meeting = potential revenge
        if last_margin <= -REVENGE_MARGIN_THRESHOLD:
            features["revenge_flag"] = 1
            features["revenge_margin"] = abs(last_margin)

    # Season series record
    if "WL" in vs_opp.columns:
        wins = (vs_opp["WL"] == "W").sum()
        losses = (vs_opp["WL"] == "L").sum()
        features["series_record_advantage"] = int(wins) - int(losses)

        # Win streak vs opponent
        streak = 0
        for result in reversed(vs_opp["WL"].tolist()):
            if result == "W":
                streak += 1
            else:
                break
        features["revenge_win_streak_vs_opp"] = streak

    return features


# ── TRAVEL & SCHEDULE DENSITY ─────────────────────────────────────────────────

# Approximate city lat/lon for distance calculation
TEAM_COORDS = {
    "ATL": (33.7573, -84.3963), "BOS": (42.3662, -71.0621), "BKN": (40.6828, -73.9753),
    "CHA": (35.2251, -80.8392), "CHI": (41.8806, -87.6742), "CLE": (41.4965, -81.6882),
    "DAL": (32.7905, -96.8103), "DEN": (39.7487, -105.0077), "DET": (42.3410, -83.0550),
    "GSW": (37.7681, -122.3877), "HOU": (29.7508, -95.3621), "IND": (39.7640, -86.1555),
    "LAC": (34.0430, -118.2673), "LAL": (34.0430, -118.2673), "MEM": (35.1382, -90.0505),
    "MIA": (25.7814, -80.1870), "MIL": (43.0451, -87.9170), "MIN": (44.9795, -93.2762),
    "NOP": (29.9490, -90.0821), "NYK": (40.7505, -73.9934), "OKC": (35.4634, -97.5151),
    "ORL": (28.5392, -81.3839), "PHI": (39.9012, -75.1720), "PHX": (33.4457, -112.0712),
    "POR": (45.5316, -122.6668), "SAC": (38.5802, -121.4997), "SAS": (29.4271, -98.4375),
    "TOR": (43.6435, -79.3791), "UTA": (40.7683, -111.9011), "WAS": (38.8981, -77.0209),
}


def compute_travel_distance(away_team: str, home_team: str) -> float:
    """Compute travel distance in miles between team cities."""
    away_coords = TEAM_COORDS.get(away_team)
    home_coords = TEAM_COORDS.get(home_team)

    if not away_coords or not home_coords:
        return 1000.0  # Default if unknown

    # Haversine formula
    lat1, lon1 = np.radians(away_coords)
    lat2, lon2 = np.radians(home_coords)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    miles = 3956 * c
    return round(float(miles), 1)


def compute_schedule_density(
    team: str,
    game_date: str,
    game_logs: pd.DataFrame,
    window_days: int = DENSITY_WINDOW_DAYS,
) -> dict:
    """
    Compute schedule density around this game.
    Heavy schedules → fatigue → worse performance, especially defense.
    """
    if game_logs.empty:
        return {"schedule_density_7d": 0, "miles_last_7d": 0.0, "fatigue_score": 0.0}

    team_games = game_logs[game_logs["TEAM_ABBREVIATION"] == team].copy()
    team_games["GAME_DATE"] = pd.to_datetime(team_games["GAME_DATE"])
    game_dt = pd.to_datetime(game_date)

    # Games in last window_days
    recent = team_games[
        (team_games["GAME_DATE"] < game_dt) &
        (team_games["GAME_DATE"] >= game_dt - timedelta(days=window_days))
    ]

    n_games = len(recent)

    # Estimate miles traveled (needs MATCHUP column)
    total_miles = 0.0
    if "MATCHUP" in recent.columns and "OPP_ABBREVIATION" in recent.columns:
        for _, row in recent.iterrows():
            is_away = "@" in str(row.get("MATCHUP", ""))
            if is_away:
                opp = row.get("OPP_ABBREVIATION", "")
                miles = compute_travel_distance(team, opp)
                total_miles += miles

    # Fatigue score: combines games + travel
    fatigue = min((n_games / DENSITY_GAME_THRESHOLD) * 0.6 + (total_miles / 5000) * 0.4, 1.0)

    return {
        "schedule_density_7d": n_games,
        "miles_last_7d": round(total_miles, 0),
        "fatigue_score": round(float(fatigue), 3),
    }


# ── MASTER MOTIVATIONAL FEATURES ─────────────────────────────────────────────

def compute_motivational_features(
    home_team: str,
    away_team: str,
    game_date: str,
    game_logs: pd.DataFrame,
    standings: pd.DataFrame,
    player_stats: pd.DataFrame,
) -> dict:
    """
    Master function: compute all motivational features for a game.
    """
    features = {}

    # Seeding stakes
    home_stakes = compute_seeding_stakes(home_team, standings, away_team)
    away_stakes = compute_seeding_stakes(away_team, standings, home_team)

    features["home_seeding_stakes"] = home_stakes["seeding_stakes"]
    features["away_seeding_stakes"] = away_stakes["seeding_stakes"]
    features["stakes_differential"] = home_stakes["seeding_stakes"] - away_stakes["seeding_stakes"]
    features["home_stakes_category"] = home_stakes.get("stakes_category", "unknown")
    features["away_stakes_category"] = away_stakes.get("stakes_category", "unknown")
    features["home_clinched"] = int(home_stakes.get("clinched", False))
    features["away_clinched"] = int(away_stakes.get("clinched", False))
    features["home_eliminated"] = int(home_stakes.get("eliminated", False))
    features["away_eliminated"] = int(away_stakes.get("eliminated", False))

    # Load management risk
    home_lm = detect_load_management_risk(home_team, game_date, game_logs, standings, player_stats)
    away_lm = detect_load_management_risk(away_team, game_date, game_logs, standings, player_stats)

    features.update({f"home_{k}": v for k, v in home_lm.items()})
    features.update({f"away_{k}": v for k, v in away_lm.items()})
    features["load_mgmt_risk_differential"] = home_lm["load_mgmt_risk"] - away_lm["load_mgmt_risk"]

    # Revenge game
    home_revenge = detect_revenge_game(home_team, away_team, game_logs)
    away_revenge = detect_revenge_game(away_team, home_team, game_logs)

    features["home_revenge_flag"] = home_revenge["revenge_flag"]
    features["away_revenge_flag"] = away_revenge["revenge_flag"]
    features["home_revenge_margin"] = home_revenge["revenge_margin"]
    features["series_record_home_adv"] = home_revenge.get("series_record_advantage", 0)

    # Travel
    travel_miles = compute_travel_distance(away_team, home_team)
    features["away_travel_miles"] = travel_miles
    features["long_travel_flag"] = int(travel_miles > 2000)
    features["cross_country_flag"] = int(travel_miles > 2500)

    # Schedule density
    home_density = compute_schedule_density(home_team, game_date, game_logs)
    away_density = compute_schedule_density(away_team, game_date, game_logs)

    features["home_schedule_density"] = home_density["schedule_density_7d"]
    features["away_schedule_density"] = away_density["schedule_density_7d"]
    features["home_fatigue_score"] = home_density["fatigue_score"]
    features["away_fatigue_score"] = away_density["fatigue_score"]
    features["fatigue_differential"] = away_density["fatigue_score"] - home_density["fatigue_score"]
    features["away_miles_7d"] = away_density["miles_last_7d"]

    # Composite "look-ahead" trap game flag
    # Away team has high seeding stakes BUT high fatigue AND this is vs weaker opponent
    features["away_trap_game_risk"] = int(
        away_stakes["seeding_stakes"] > 0.7 and
        away_density["fatigue_score"] > 0.5 and
        home_stakes["seeding_stakes"] < 0.3
    )

    return features
