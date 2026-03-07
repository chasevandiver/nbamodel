"""
NBA Data Ingestion Module
Pulls from NBA Stats API, Basketball Reference, ESPN, and odds APIs.
"""
import os
import time
import json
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

NBA_STATS_BASE = "https://stats.nba.com/stats"
ODDS_API_BASE = "https://api.the-odds-api.com/v4"

NBA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}

# Connect timeout, read timeout (stats.nba.com can be very slow)
NBA_TIMEOUT = (10, 60)


def get_nba_stats(endpoint: str, params: dict, retries: int = 5) -> Optional[dict]:
    """Fetch from NBA Stats API with retry logic."""
    url = f"{NBA_STATS_BASE}/{endpoint}"
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=NBA_HEADERS, params=params, timeout=NBA_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning(f"Attempt {attempt+1} failed for {endpoint}: {e}")
            if attempt < retries - 1:
                backoff = min(2 ** attempt * 5, 60)  # 5s, 10s, 20s, 40s, capped at 60s
                logger.info(f"Retrying {endpoint} in {backoff}s...")
                time.sleep(backoff)
    logger.error(f"All {retries} attempts failed for {endpoint}")
    return None


def nba_json_to_df(data: dict, result_set_index: int = 0) -> pd.DataFrame:
    """Convert NBA Stats API JSON response to DataFrame."""
    rs = data["resultSets"][result_set_index]
    return pd.DataFrame(rs["rowSet"], columns=rs["headers"])


def fetch_team_stats(season: str = "2024-25", season_type: str = "Regular Season") -> pd.DataFrame:
    """Fetch team advanced stats (ORtg, DRtg, Net Rating, Pace, etc.)."""
    logger.info(f"Fetching team advanced stats: {season}")
    data = get_nba_stats("leaguedashteamstats", {
        "Season": season,
        "SeasonType": season_type,
        "MeasureType": "Advanced",
        "PerMode": "PerGame",
        "PaceAdjust": "N",
        "PlusMinus": "N",
        "Rank": "N",
        "Outcome": "",
        "Location": "",
        "Month": "0",
        "SeasonSegment": "",
        "DateFrom": "",
        "DateTo": "",
        "OpponentTeamID": "0",
        "VsConference": "",
        "VsDivision": "",
        "GameSegment": "",
        "Period": "0",
        "LastNGames": "0",
        "GameScope": "",
        "PlayerExperience": "",
        "PlayerPosition": "",
        "StarterBench": "",
    })
    if data:
        return nba_json_to_df(data)
    return pd.DataFrame()


def fetch_team_game_logs(season: str = "2024-25", team_id: Optional[str] = None) -> pd.DataFrame:
    """Fetch game-by-game logs for all teams."""
    logger.info(f"Fetching game logs: {season}")
    params = {
        "Season": season,
        "SeasonType": "Regular Season",
        "MeasureType": "Base",
        "PerMode": "PerGame",
        "PaceAdjust": "N",
        "PlusMinus": "N",
        "Rank": "N",
        "LeagueID": "00",
        "Sorter": "DATE",
        "Direction": "ASC",
        "DateFrom": "",
        "DateTo": "",
    }
    data = get_nba_stats("leaguegamelog", params)
    if data:
        df = nba_json_to_df(data)
        if team_id:
            df = df[df["TEAM_ID"] == team_id]
        return df
    return pd.DataFrame()


def fetch_player_stats(season: str = "2024-25") -> pd.DataFrame:
    """Fetch player advanced stats for impact modeling."""
    logger.info(f"Fetching player stats: {season}")
    data = get_nba_stats("leaguedashplayerstats", {
        "Season": season,
        "SeasonType": "Regular Season",
        "MeasureType": "Advanced",
        "PerMode": "PerGame",
        "PaceAdjust": "N",
        "PlusMinus": "N",
        "Rank": "N",
        "LeagueID": "00",
        "College": "",
        "Conference": "",
        "Country": "",
        "DateFrom": "",
        "DateTo": "",
        "Division": "",
        "DraftPick": "",
        "DraftYear": "",
        "GameScope": "",
        "GameSegment": "",
        "Height": "",
        "LastNGames": "0",
        "Location": "",
        "Month": "0",
        "OpponentTeamID": "0",
        "Outcome": "",
        "PORound": "0",
        "Period": "0",
        "PlayerExperience": "",
        "PlayerPosition": "",
        "Season": season,
        "SeasonSegment": "",
        "ShotClockRange": "",
        "StarterBench": "",
        "TeamID": "0",
        "TwoWay": "0",
        "VsConference": "",
        "VsDivision": "",
        "Weight": "",
    })
    if data:
        return nba_json_to_df(data)
    return pd.DataFrame()


def fetch_injuries() -> pd.DataFrame:
    """Scrape injury reports from ESPN."""
    logger.info("Fetching injury reports from ESPN")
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
        return pd.DataFrame(rows)
    except Exception as e:
        logger.error(f"Injury scrape failed: {e}")
        return pd.DataFrame()


def fetch_odds(sport: str = "basketball_nba", regions: str = "us", markets: str = "spreads") -> list:
    """Fetch current odds from The Odds API."""
    api_key = os.getenv("ODDS_API_KEY", "")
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


def fetch_todays_games() -> pd.DataFrame:
    """Fetch today's NBA schedule from NBA Stats API."""
    today = datetime.now().strftime("%m/%d/%Y")
    data = get_nba_stats("scoreboardv2", {
        "DayOffset": "0",
        "GameDate": today,
        "LeagueID": "00",
    })
    if data:
        return nba_json_to_df(data, result_set_index=0)
    return pd.DataFrame()


def save_raw(data: pd.DataFrame, name: str) -> Path:
    """Save raw data with timestamp."""
    ts = datetime.now().strftime("%Y%m%d")
    path = RAW_DIR / f"{name}_{ts}.parquet"
    data.to_parquet(path, index=False)
    logger.info(f"Saved {len(data)} rows to {path}")
    return path


def ingest_full_season(season: str = "2024-25"):
    """Ingest all data for a season."""
    logger.info(f"=== Full Season Ingest: {season} ===")
    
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
