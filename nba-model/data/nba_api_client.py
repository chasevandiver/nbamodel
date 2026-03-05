"""
NBA Data Ingestion Client
Pulls from: nba_api (official NBA stats), ESPN, The Odds API
"""

import time
import requests
import pandas as pd
from datetime import datetime, date, timedelta
from loguru import logger
from nba_api.stats.endpoints import (
    leaguegamefinder,
    teamdashboardbygeneralsplits,
    teamdashboardbyopponent,
    boxscoreadvancedv3,
    boxscoretraditionalv3,
    leaguedashteamstats,
    leaguedashplayerstats,
    playercareerstats,
    commonteamroster,
)
from nba_api.stats.static import teams as nba_teams_static
import os
from dotenv import load_dotenv

load_dotenv()

# Map 3-letter abbreviations
TEAM_ABBREV = {t["abbreviation"]: t["id"] for t in nba_teams_static.get_teams()}


class NBADataClient:
    """Handles all NBA Stats API calls with rate limiting."""

    BASE_DELAY = 0.6  # Seconds between requests (API rate limit)

    def __init__(self):
        self.headers = {
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://www.nba.com/",
            "Origin": "https://www.nba.com",
        }

    def _sleep(self):
        time.sleep(self.BASE_DELAY)

    def get_season_games(self, season: str = "2023-24") -> pd.DataFrame:
        """
        Pull all games for a season.
        season format: '2023-24'
        """
        logger.info(f"Pulling games for season {season}")
        self._sleep()
        finder = leaguegamefinder.LeagueGameFinder(
            season_nullable=season,
            league_id_nullable="00",
        )
        df = finder.get_data_frames()[0]
        # Deduplicate (each game appears twice, one per team)
        df = df[df["MATCHUP"].str.contains("vs\.")].copy()
        return df

    def get_team_advanced_stats(self, season: str = "2023-24") -> pd.DataFrame:
        """Pull team-level advanced stats for the season."""
        logger.info(f"Pulling advanced team stats for {season}")
        self._sleep()
        stats = leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            per_mode_simple="Per100Possessions",
            measure_type_simple="Advanced",
        )
        return stats.get_data_frames()[0]

    def get_boxscore_advanced(self, game_id: str) -> dict:
        """Get advanced box score for a single game."""
        self._sleep()
        try:
            box = boxscoreadvancedv3.BoxScoreAdvancedV3(game_id=game_id)
            return {
                "team_stats": box.get_data_frames()[1],
                "player_stats": box.get_data_frames()[0],
            }
        except Exception as e:
            logger.error(f"Error fetching boxscore {game_id}: {e}")
            return None

    def get_player_stats(self, season: str = "2023-24") -> pd.DataFrame:
        """Pull player-level stats."""
        self._sleep()
        stats = leaguedashplayerstats.LeagueDashPlayerStats(
            season=season,
            per_mode_simple="PerGame",
            measure_type_simple="Advanced",
        )
        return stats.get_data_frames()[0]

    def get_historical_bulk(self, start_season: int = 2014, end_season: int = 2023) -> pd.DataFrame:
        """Pull multiple seasons of game data."""
        all_games = []
        for yr in range(start_season, end_season + 1):
            season_str = f"{yr}-{str(yr+1)[2:]}"
            try:
                games = self.get_season_games(season_str)
                games["season_year"] = yr
                all_games.append(games)
                logger.info(f"  Pulled {len(games)} games for {season_str}")
            except Exception as e:
                logger.error(f"Failed to pull {season_str}: {e}")
        return pd.concat(all_games, ignore_index=True) if all_games else pd.DataFrame()


class OddsAPIClient:
    """
    Pulls live and historical odds from The Odds API (theodds-api.com).
    Requires free/paid API key.
    """

    BASE_URL = "https://api.the-odds-api.com/v4"

    def __init__(self):
        self.api_key = os.getenv("THE_ODDS_API_KEY")
        if not self.api_key:
            logger.warning("THE_ODDS_API_KEY not set — odds features will be unavailable")

    def get_upcoming_odds(self) -> list:
        """Fetch current NBA spreads and totals."""
        url = f"{self.BASE_URL}/sports/basketball_nba/odds"
        params = {
            "apiKey": self.api_key,
            "regions": "us",
            "markets": "spreads,totals,h2h",
            "oddsFormat": "american",
        }
        try:
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"Odds API error: {e}")
            return []

    def parse_odds(self, raw_odds: list) -> pd.DataFrame:
        """Parse raw odds API response into clean DataFrame."""
        rows = []
        for game in raw_odds:
            home = game.get("home_team", "")
            away = game.get("away_team", "")
            game_id = game.get("id", "")
            commence = game.get("commence_time", "")

            for bookmaker in game.get("bookmakers", []):
                book = bookmaker["key"]
                markets = {m["key"]: m for m in bookmaker.get("markets", [])}

                spread_mkt = markets.get("spreads", {})
                row = {"game_id": game_id, "home_team": home, "away_team": away,
                       "commence_time": commence, "bookmaker": book}

                for outcome in spread_mkt.get("outcomes", []):
                    if outcome["name"] == home:
                        row["home_spread"] = outcome["point"]
                        row["home_spread_price"] = outcome["price"]
                    else:
                        row["away_spread"] = outcome["point"]
                        row["away_spread_price"] = outcome["price"]
                rows.append(row)

        return pd.DataFrame(rows)


class ESPNClient:
    """
    Pulls injury reports and game data from ESPN's public API.
    No API key required.
    """

    BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"

    def get_todays_scoreboard(self) -> dict:
        url = f"{self.BASE}/scoreboard"
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            logger.error(f"ESPN scoreboard error: {e}")
            return {}

    def get_injuries(self) -> pd.DataFrame:
        """Pull current injury report for all teams."""
        url = "https://site.api.espn.com/apis/fantasy/v2/games/fba/news/injuries"
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            logger.error(f"ESPN injuries error: {e}")
            return pd.DataFrame()

        injuries = []
        for item in data.get("items", []):
            athlete = item.get("athlete", {})
            injuries.append({
                "player_id": athlete.get("id"),
                "player_name": f"{athlete.get('firstName','')} {athlete.get('lastName','')}",
                "team": athlete.get("team", {}).get("abbreviation", ""),
                "status": item.get("injuries", [{}])[0].get("status", ""),
                "detail": item.get("injuries", [{}])[0].get("detail", ""),
                "return_date": item.get("injuries", [{}])[0].get("returnDate", ""),
                "report_date": date.today().isoformat(),
            })
        return pd.DataFrame(injuries)

    def get_team_roster(self, team_abbrev: str) -> pd.DataFrame:
        """Pull current roster for a team."""
        url = f"{self.BASE}/teams/{team_abbrev}/roster"
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            logger.error(f"ESPN roster error: {e}")
            return pd.DataFrame()

        players = []
        for athlete in data.get("athletes", []):
            players.append({
                "player_id": athlete.get("id"),
                "player_name": athlete.get("displayName"),
                "position": athlete.get("position", {}).get("abbreviation"),
                "jersey": athlete.get("jersey"),
            })
        return pd.DataFrame(players)
