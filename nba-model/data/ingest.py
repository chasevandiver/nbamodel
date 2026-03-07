"""
NBA Data Ingestion Module — balldontlie edition
Replaces stats.nba.com calls (blocked on Render) with balldontlie.io API.
balldontlie is free, no API key required for basic use, cloud-friendly.

Drop-in replacement for data/ingest.py — same function signatures.
"""
import os
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests
import pandas as pd
from bs4 import BeautifulSoup
from loguru import logger

RAW_DIR = Path(__file__).parent / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

BDL_BASE = "https://api.balldontlie.io/v1"
ODDS_API_BASE = "https://api.the-odds-api.com/v4"

# balldontlie free tier: 30 req/min — stay well under
BDL_DELAY = 2.5  # seconds between requests

# Team abbreviation map: balldontlie full name → our abbreviation
TEAM_ABB_MAP = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP", "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS",
}


# =============================================================================
# CORE BALLDONTLIE FETCHER
# =============================================================================

def _bdl_get(endpoint: str, params: dict = None, retries: int = 3) -> Optional[dict]:
    """Fetch from balldontlie API with retry logic."""
    url = f"{BDL_BASE}/{endpoint}"
    headers = {}
    api_key = os.getenv("BALLDONTLIE_API_KEY", "")
    if api_key:
        headers["Authorization"] = api_key

    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=20)
            if resp.status_code == 429:
                logger.warning("Rate limited by balldontlie, sleeping 60s...")
                time.sleep(60)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning(f"balldontlie attempt {attempt + 1} failed for {endpoint}: {e}")
            if attempt < retries - 1:
                time.sleep(5)
    logger.error(f"All {retries} attempts failed for balldontlie/{endpoint}")
    return None


def _bdl_get_all(endpoint: str, params: dict = None) -> list:
    """Paginate through all results from a balldontlie endpoint."""
    params = params or {}
    params["per_page"] = 100
    all_data = []
    cursor = None

    while True:
        if cursor:
            params["cursor"] = cursor
        result = _bdl_get(endpoint, params)
        if not result:
            break
        all_data.extend(result.get("data", []))
        meta = result.get("meta", {})
        cursor = meta.get("next_cursor")
        if not cursor:
            break
        time.sleep(BDL_DELAY)

    return all_data


# =============================================================================
# PUBLIC FUNCTIONS (same signatures as original ingest.py)
# =============================================================================

def fetch_todays_games() -> pd.DataFrame:
    """Fetch today's NBA schedule from balldontlie."""
    today = datetime.now().strftime("%Y-%m-%d")
    logger.info(f"Fetching today's games ({today}) from balldontlie...")

    data = _bdl_get("games", {
        "dates[]": today,
        "per_page": 30,
    })
    if not data or not data.get("data"):
        logger.info("No games found for today.")
        return pd.DataFrame()

    rows = []
    for g in data["data"]:
        home = g.get("home_team", {})
        away = g.get("visitor_team", {})
        rows.append({
            "GAME_ID": str(g["id"]),
            "GAME_DATE_EST": today,
            "HOME_TEAM_ID": TEAM_ABB_MAP.get(home.get("full_name", ""), home.get("abbreviation", "")),
            "VISITOR_TEAM_ID": TEAM_ABB_MAP.get(away.get("full_name", ""), away.get("abbreviation", "")),
            "HOME_TEAM_ABBREVIATION": home.get("abbreviation", ""),
            "VISITOR_TEAM_ABBREVIATION": away.get("abbreviation", ""),
            "HOME_TEAM_NAME": home.get("full_name", ""),
            "VISITOR_TEAM_NAME": away.get("full_name", ""),
            "GAME_STATUS_TEXT": g.get("status", ""),
            "HOME_TEAM_SCORE": g.get("home_team_score"),
            "VISITOR_TEAM_SCORE": g.get("visitor_team_score"),
        })

    df = pd.DataFrame(rows)
    logger.info(f"Found {len(df)} games today.")
    return df


def fetch_team_game_logs(season: str = "2024-25", team_id: Optional[str] = None) -> pd.DataFrame:
    """Fetch recent game logs for all teams from balldontlie."""
    # Convert "2024-25" → seasons param for balldontlie
    start_year = int(season.split("-")[0])
    logger.info(f"Fetching game logs for {season} from balldontlie...")

    # Get last 60 days of games as a proxy for recent form
    date_from = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
    date_to = datetime.now().strftime("%Y-%m-%d")

    games = _bdl_get_all("games", {
        "seasons[]": start_year,
        "start_date": date_from,
        "end_date": date_to,
    })

    if not games:
        logger.warning("No game logs returned from balldontlie.")
        return pd.DataFrame()

    rows = []
    for g in games:
        home = g.get("home_team", {})
        away = g.get("visitor_team", {})
        home_abb = TEAM_ABB_MAP.get(home.get("full_name", ""), home.get("abbreviation", ""))
        away_abb = TEAM_ABB_MAP.get(away.get("full_name", ""), away.get("abbreviation", ""))

        # Home team row
        rows.append({
            "GAME_ID": str(g["id"]),
            "GAME_DATE": g.get("date", "")[:10],
            "TEAM_ID": home_abb,
            "TEAM_ABBREVIATION": home_abb,
            "MATCHUP": f"{home_abb} vs. {away_abb}",
            "WL": "W" if (g.get("home_team_score") or 0) > (g.get("visitor_team_score") or 0) else "L",
            "PTS": g.get("home_team_score"),
            "OPP_PTS": g.get("visitor_team_score"),
            "HOME_AWAY": "HOME",
        })
        # Away team row
        rows.append({
            "GAME_ID": str(g["id"]),
            "GAME_DATE": g.get("date", "")[:10],
            "TEAM_ID": away_abb,
            "TEAM_ABBREVIATION": away_abb,
            "MATCHUP": f"{away_abb} @ {home_abb}",
            "WL": "W" if (g.get("visitor_team_score") or 0) > (g.get("home_team_score") or 0) else "L",
            "PTS": g.get("visitor_team_score"),
            "OPP_PTS": g.get("home_team_score"),
            "HOME_AWAY": "AWAY",
        })

    df = pd.DataFrame(rows)
    if team_id:
        df = df[df["TEAM_ABBREVIATION"] == team_id]

    logger.info(f"Fetched {len(df)} team-game rows.")
    return df


def fetch_team_stats(season: str = "2024-25", season_type: str = "Regular Season") -> pd.DataFrame:
    """
    Build team-level aggregate stats from balldontlie game logs.
    Computes win%, avg pts, avg pts allowed, point differential as proxies
    for the advanced stats (ORtg, DRtg) that stats.nba.com would provide.
    """
    logger.info(f"Building team stats from balldontlie game logs ({season})...")
    game_logs = fetch_team_game_logs(season)

    if game_logs.empty:
        return pd.DataFrame()

    # Aggregate per team
    stats = []
    for team_abb, group in game_logs.groupby("TEAM_ABBREVIATION"):
        completed = group.dropna(subset=["PTS", "OPP_PTS"])
        if completed.empty:
            continue
        wins = (completed["WL"] == "W").sum()
        gp = len(completed)
        avg_pts = completed["PTS"].mean()
        avg_opp_pts = completed["OPP_PTS"].mean()
        stats.append({
            "TEAM_ID": team_abb,
            "TEAM_ABBREVIATION": team_abb,
            "GP": gp,
            "W": wins,
            "L": gp - wins,
            "W_PCT": wins / gp if gp > 0 else 0,
            "PTS": avg_pts,
            "OPP_PTS": avg_opp_pts,
            "PLUS_MINUS": avg_pts - avg_opp_pts,
            # Rough proxies — not true ORtg/DRtg but usable for model features
            "OFF_RATING": avg_pts,
            "DEF_RATING": avg_opp_pts,
            "NET_RATING": avg_pts - avg_opp_pts,
        })

    df = pd.DataFrame(stats)
    logger.info(f"Built stats for {len(df)} teams.")
    return df


def fetch_player_stats(season: str = "2024-25") -> pd.DataFrame:
    """Fetch player season averages from balldontlie."""
    start_year = int(season.split("-")[0])
    logger.info(f"Fetching player stats for {season} from balldontlie...")

    players = _bdl_get_all("season_averages", {"season": start_year})
    if not players:
        logger.warning("No player stats returned.")
        return pd.DataFrame()

    rows = []
    for p in players:
        rows.append({
            "PLAYER_ID": p.get("player_id"),
            "PLAYER_NAME": f"{p.get('player', {}).get('first_name', '')} {p.get('player', {}).get('last_name', '')}".strip(),
            "TEAM_ABBREVIATION": "",  # not in season_averages endpoint
            "GP": p.get("games_played", 0),
            "PTS": p.get("pts", 0),
            "REB": p.get("reb", 0),
            "AST": p.get("ast", 0),
            "STL": p.get("stl", 0),
            "BLK": p.get("blk", 0),
            "FG_PCT": p.get("fg_pct", 0),
            "FG3_PCT": p.get("fg3_pct", 0),
            "FT_PCT": p.get("ft_pct", 0),
            "MIN": p.get("min", "0"),
        })

    df = pd.DataFrame(rows)
    logger.info(f"Fetched stats for {len(df)} players.")
    return df


def fetch_injuries() -> pd.DataFrame:
    """Scrape injury reports from ESPN (unchanged — ESPN is accessible from Render)."""
    logger.info("Fetching injury reports from ESPN...")
    url = "https://www.espn.com/nba/injuries"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        soup = BeautifulSoup(resp.text, "lxml")
        rows = []
        for table in soup.find_all("table", class_="Table"):
            team_header = table.find_previous("div", class_="Table__Title")
            team = team_header.text.strip() if team_header else "Unknown"
            for row in table.find_all("tr")[1:]:
                cols = row.find_all("td")
                if len(cols) >= 4:
                    rows.append({
                        "team": team,
                        "player": cols[0].text.strip(),
                        "position": cols[1].text.strip(),
                        "date": cols[2].text.strip(),
                        "status": cols[3].text.strip(),
                        "detail": cols[4].text.strip() if len(cols) > 4 else "",
                    })
        df = pd.DataFrame(rows)
        logger.info(f"Fetched {len(df)} injury entries.")
        return df
    except Exception as e:
        logger.error(f"Injury scrape failed: {e}")
        return pd.DataFrame()


def fetch_odds(sport: str = "basketball_nba", regions: str = "us", markets: str = "spreads") -> list:
    """Fetch current odds from The Odds API (unchanged)."""
    api_key = os.getenv("ODDS_API_KEY", "") or os.getenv("THE_ODDS_API_KEY", "")
    if not api_key:
        logger.warning("No ODDS_API_KEY set — skipping odds fetch")
        return []
    url = f"{ODDS_API_BASE}/sports/{sport}/odds/"
    params = {
        "apiKey": api_key,
        "regions": regions,
        "markets": markets,
        "oddsFormat": "american",
        "dateFormat": "iso",
    }
    try:
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error(f"Odds fetch failed: {e}")
        return []


def save_raw(data: pd.DataFrame, name: str) -> Path:
    """Save raw data with timestamp."""
    ts = datetime.now().strftime("%Y%m%d")
    path = RAW_DIR / f"{name}_{ts}.parquet"
    data.to_parquet(path, index=False)
    logger.info(f"Saved {len(data)} rows to {path}")
    return path


def ingest_full_season(season: str = "2024-25"):
    """Ingest all data for a season using balldontlie."""
    logger.info(f"=== Full Season Ingest (balldontlie): {season} ===")

    team_stats = fetch_team_stats(season)
    if not team_stats.empty:
        save_raw(team_stats, f"team_advanced_{season.replace('-', '_')}")

    game_logs = fetch_team_game_logs(season)
    if not game_logs.empty:
        save_raw(game_logs, f"game_logs_{season.replace('-', '_')}")

    player_stats = fetch_player_stats(season)
    if not player_stats.empty:
        save_raw(player_stats, f"player_advanced_{season.replace('-', '_')}")

    injuries = fetch_injuries()
    if not injuries.empty:
        save_raw(injuries, "injuries_latest")

    logger.info("Season ingest complete.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", default="2024-25")
    args = parser.parse_args()
    ingest_full_season(args.season)
