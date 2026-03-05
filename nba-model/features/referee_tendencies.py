"""
Referee Tendency Module
=======================
Referees have measurable, consistent tendencies that affect game outcomes.
This is one of the most underused edges in public models.

What we track per referee:
- Foul rate (fouls called per 48 min) — higher fouls = more free throws = slower pace
- Home whistle bias — do they favor home teams?
- Pace impact — games they ref tend to be faster/slower than average
- Total points impact — over/under implications
- Biggest ref crew effects (3 refs per game, crew matters more than individual)

Data source: Official NBA referee assignments (released ~1 hour before tip)
Historical ref data: stats.nba.com + basketball-reference
"""

import requests
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional
from loguru import logger
from bs4 import BeautifulSoup

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ── NBA AVERAGE BASELINES ─────────────────────────────────────────────────────
NBA_AVG_FOULS_PER_48 = 42.0          # Total fouls per game (both teams)
NBA_AVG_FTA_PER_FOUL = 1.65          # Free throw attempts per foul called
NBA_AVG_POSSESSIONS = 98.0
NBA_AVG_HOME_WIN_PCT = 0.594          # Historical NBA home win %
NBA_AVG_TOTAL = 225.0                 # Recent NBA average total points


# ── REFEREE DATABASE ──────────────────────────────────────────────────────────

# Historical referee tendency data (populated from historical scraping)
# Format: ref_name -> stats dict
# These are illustrative values — real system populates from historical game data
REFEREE_PROFILES = {
    "Scott Foster": {
        "foul_rate_per_48": 45.2,
        "home_foul_advantage": 1.8,    # Home team gets X more fouls called in their favor
        "pace_impact": -1.2,            # Games are X possessions slower than avg
        "total_points_impact": -4.1,    # Games score X points fewer than avg
        "home_ats_cover_rate": 0.541,   # Home team ATS cover rate in his games
        "games_reffed": 312,
    },
    "Tony Brothers": {
        "foul_rate_per_48": 46.8,
        "home_foul_advantage": 2.1,
        "pace_impact": 0.8,
        "total_points_impact": 2.3,
        "home_ats_cover_rate": 0.558,
        "games_reffed": 287,
    },
    "Marc Davis": {
        "foul_rate_per_48": 43.1,
        "home_foul_advantage": 1.2,
        "pace_impact": 1.9,
        "total_points_impact": 3.8,
        "home_ats_cover_rate": 0.521,
        "games_reffed": 298,
    },
    "Kane Fitzgerald": {
        "foul_rate_per_48": 41.2,
        "home_foul_advantage": 0.9,
        "pace_impact": -0.5,
        "total_points_impact": -1.2,
        "home_ats_cover_rate": 0.508,
        "games_reffed": 201,
    },
    "default": {
        "foul_rate_per_48": NBA_AVG_FOULS_PER_48,
        "home_foul_advantage": 1.5,
        "pace_impact": 0.0,
        "total_points_impact": 0.0,
        "home_ats_cover_rate": 0.500,
        "games_reffed": 0,
    },
}


# ── REFEREE ASSIGNMENT SCRAPER ────────────────────────────────────────────────

def fetch_todays_referee_assignments() -> dict[str, list[str]]:
    """
    Scrape today's referee assignments.
    NBA releases assignments ~1-2 hours before tip-off.
    
    Source: official.nba.com or third-party scrapers.
    Returns: {game_id: [ref1_name, ref2_name, ref3_name]}
    """
    url = "https://official.nba.com/referee-assignments/"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    try:
        resp = requests.get(url, headers=headers, timeout=20)
        soup = BeautifulSoup(resp.text, "lxml")
        assignments = {}

        # Parse assignment table (structure varies — this is illustrative)
        for row in soup.find_all("tr"):
            cols = [td.get_text(strip=True) for td in row.find_all("td")]
            if len(cols) >= 4:
                game_info = cols[0]
                refs = [c for c in cols[1:4] if c]
                if refs:
                    assignments[game_info] = refs

        logger.info(f"Ref assignments: {len(assignments)} games found")
        return assignments

    except Exception as e:
        logger.warning(f"Ref assignment scrape failed: {e} — using defaults")
        return {}


def build_ref_history_from_games(game_logs: pd.DataFrame) -> pd.DataFrame:
    """
    Build referee tendency profiles from historical game logs.
    Requires game logs to have referee data (from NBA API boxscores).
    
    This is how you build the REFEREE_PROFILES dict above from real data.
    """
    if "REF_1" not in game_logs.columns:
        logger.warning("Game logs have no referee data. Ref profiles will use defaults.")
        return pd.DataFrame()

    all_refs = []
    for _, row in game_logs.iterrows():
        for ref_col in ["REF_1", "REF_2", "REF_3"]:
            ref = row.get(ref_col, "")
            if ref:
                all_refs.append({
                    "ref_name": ref,
                    "total_fouls": row.get("TOTAL_FOULS", NBA_AVG_FOULS_PER_48),
                    "home_pts": row.get("HOME_PTS", 0),
                    "away_pts": row.get("AWAY_PTS", 0),
                    "total_pts": row.get("HOME_PTS", 0) + row.get("AWAY_PTS", 0),
                    "possessions": row.get("POSSESSIONS", NBA_AVG_POSSESSIONS),
                    "home_covered": row.get("HOME_COVERED", None),
                })

    if not all_refs:
        return pd.DataFrame()

    ref_df = pd.DataFrame(all_refs)
    profiles = ref_df.groupby("ref_name").agg(
        games=("ref_name", "count"),
        avg_fouls=("total_fouls", "mean"),
        avg_total_pts=("total_pts", "mean"),
        avg_possessions=("possessions", "mean"),
        home_cover_rate=("home_covered", "mean"),
    ).reset_index()

    profiles["foul_rate_deviation"] = profiles["avg_fouls"] - NBA_AVG_FOULS_PER_48
    profiles["pts_deviation"] = profiles["avg_total_pts"] - NBA_AVG_TOTAL
    profiles["pace_deviation"] = profiles["avg_possessions"] - NBA_AVG_POSSESSIONS

    return profiles


# ── CREW-LEVEL ANALYSIS ───────────────────────────────────────────────────────

def compute_crew_tendencies(ref_names: list[str]) -> dict:
    """
    Compute aggregate crew tendencies from 3 individual refs.
    Crew effects are stronger than individual ref effects.
    """
    if not ref_names:
        return REFEREE_PROFILES["default"].copy()

    crew_stats = []
    for name in ref_names:
        profile = REFEREE_PROFILES.get(name, REFEREE_PROFILES["default"])
        crew_stats.append(profile)

    # Average across crew
    crew = {
        "refs": ref_names,
        "foul_rate_per_48": np.mean([s["foul_rate_per_48"] for s in crew_stats]),
        "home_foul_advantage": np.mean([s["home_foul_advantage"] for s in crew_stats]),
        "pace_impact": np.mean([s["pace_impact"] for s in crew_stats]),
        "total_points_impact": np.mean([s["total_points_impact"] for s in crew_stats]),
        "home_ats_cover_rate": np.mean([s["home_ats_cover_rate"] for s in crew_stats]),
    }

    # Deviations from NBA average
    crew["foul_rate_deviation"] = crew["foul_rate_per_48"] - NBA_AVG_FOULS_PER_48
    crew["pace_deviation"] = crew["pace_impact"]  # Already a delta
    crew["pts_deviation"] = crew["total_points_impact"]
    crew["home_bias_deviation"] = crew["home_foul_advantage"] - 1.5  # 1.5 = historical avg

    return crew


# ── SPREAD IMPACT ESTIMATION ──────────────────────────────────────────────────

def estimate_ref_spread_impact(
    home_team: str,
    away_team: str,
    ref_names: list[str],
    home_net_rating: float,
    away_net_rating: float,
) -> dict:
    """
    Estimate how this referee crew shifts the game spread.

    Key mechanisms:
    1. High foul refs → more FT attempts → better for better FT shooting team
    2. Pace impact → affects teams differently (fast teams hurt by slow refs)
    3. Home whistle bias → amplifies or dampens home court advantage
    """
    crew = compute_crew_tendencies(ref_names)

    # Home court adjustment based on ref home bias
    # Standard home court = ~3.0 pts. Refs with strong home bias amplify this.
    base_home_court = 3.0
    ref_home_court = base_home_court + (crew["home_bias_deviation"] * 0.4)

    # Pace impact on spread:
    # High-pace refs benefit the better offensive team slightly
    net_diff = home_net_rating - away_net_rating
    pace_spread_effect = crew["pace_deviation"] * (net_diff / 100) * 0.15

    # Total spread shift from ref crew
    ref_spread_shift = (ref_home_court - base_home_court) + pace_spread_effect

    return {
        "ref_names": ref_names,
        "crew_foul_rate": round(crew["foul_rate_per_48"], 2),
        "crew_foul_deviation": round(crew["foul_rate_deviation"], 2),
        "crew_pace_impact": round(crew["pace_impact"], 2),
        "crew_pts_impact": round(crew["total_points_impact"], 2),
        "crew_home_bias": round(crew["home_foul_advantage"], 2),
        "home_bias_deviation": round(crew["home_bias_deviation"], 2),
        "ref_spread_shift": round(ref_spread_shift, 3),
        "adjusted_home_court": round(ref_home_court, 3),
        "crew_home_ats_rate": round(crew["home_ats_cover_rate"], 4),
    }


def get_referee_features(
    game_id: str,
    home_team: str,
    away_team: str,
    ref_assignments: dict[str, list[str]],
    home_net_rating: float = 0.0,
    away_net_rating: float = 0.0,
) -> dict:
    """
    Master function: get all referee features for a game.
    """
    # Find refs for this game
    ref_names = []
    for key, refs in ref_assignments.items():
        if home_team in key or away_team in key:
            ref_names = refs
            break

    if not ref_names:
        logger.debug(f"No ref assignment found for {away_team}@{home_team} — using league avg")

    impact = estimate_ref_spread_impact(
        home_team, away_team, ref_names,
        home_net_rating, away_net_rating
    )

    return {
        "ref_foul_rate": impact["crew_foul_rate"],
        "ref_foul_deviation": impact["crew_foul_deviation"],
        "ref_pace_impact": impact["crew_pace_impact"],
        "ref_pts_impact": impact["crew_pts_impact"],
        "ref_home_bias": impact["crew_home_bias"],
        "ref_home_bias_deviation": impact["home_bias_deviation"],
        "ref_spread_shift": impact["ref_spread_shift"],
        "ref_adjusted_home_court": impact["adjusted_home_court"],
        "ref_home_ats_rate": impact["crew_home_ats_rate"],
        "ref_known": len(ref_names) > 0,
    }
