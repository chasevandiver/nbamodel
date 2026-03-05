"""
Data Ingestion Engine
Pulls from: NBA Stats API, Basketball Reference, The Odds API, ESPN Injuries
"""

import os
import time
import json
import logging
from datetime import date, datetime, timedelta
from typing import Optional, List, Dict, Any

import requests
import pandas as pd
from bs4 import BeautifulSoup
from nba_api.stats.endpoints import (
    leaguegamefinder,
    teamdashboardbygeneralsplits,
    boxscoreadvancedv2,
    boxscoretraditionalv2,
    teamgamelog,
    playergamelog,
    leaguedashteamstats,
    leaguedashplayerstats,
    leaguestandings,
)
from nba_api.stats.static import teams as nba_teams_static
from sqlalchemy.orm import Session
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

from data.database import get_session, Team, Player, Game, TeamGameStats, PlayerGameStats, BettingLine, InjuryReport

# Rate limiting — NBA API is strict
NBA_API_DELAY = 0.6  # seconds between requests


# =============================================================================
# TEAM INGESTION
# =============================================================================

def ingest_teams(session: Session) -> None:
    """Populate teams table from NBA static data."""
    logger.info("Ingesting teams...")
    all_teams = nba_teams_static.get_teams()

    for t in all_teams:
        existing = session.query(Team).filter_by(team_id=t["abbreviation"]).first()
        if not existing:
            team = Team(
                team_id=t["abbreviation"],
                full_name=t["full_name"],
                city=t["city"],
            )
            session.add(team)

    # Add altitude data for high-altitude arenas
    altitude_map = {
        "DEN": 5280,   # Ball Arena, Denver
        "UTA": 4330,   # Delta Center, Salt Lake City
        "PHX": 1086,   # Footprint Center, Phoenix
        "SAS": 650,    # Frost Bank Center, San Antonio
        "DAL": 430,
    }
    for abbr, alt in altitude_map.items():
        team = session.query(Team).filter_by(team_id=abbr).first()
        if team:
            team.altitude_ft = alt

    session.commit()
    logger.info(f"✅ {len(all_teams)} teams ingested.")


# =============================================================================
# GAME & BOX SCORE INGESTION
# =============================================================================

def ingest_season_games(session: Session, season: str = "2023-24") -> int:
    """
    Pull all games for a given season and store box scores.
    season format: "2023-24"
    """
    logger.info(f"Ingesting games for season {season}...")

    finder = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        league_id_nullable="00",
        season_type_nullable="Regular Season",
    )
    time.sleep(NBA_API_DELAY)

    games_df = finder.get_data_frames()[0]

    # Deduplicate to unique games
    game_ids = games_df["GAME_ID"].unique()
    count = 0

    for game_id in game_ids:
        if session.query(Game).filter_by(game_id=game_id).first():
            continue  # Already ingested

        game_rows = games_df[games_df["GAME_ID"] == game_id]
        if len(game_rows) < 2:
            continue

        # Determine home/away from MATCHUP (contains "vs." for home, "@" for away)
        home_row = game_rows[game_rows["MATCHUP"].str.contains("vs\.")].iloc[0]
        away_row = game_rows[game_rows["MATCHUP"].str.contains("@")].iloc[0]

        game_date = pd.to_datetime(home_row["GAME_DATE"]).date()

        game = Game(
            game_id=game_id,
            season=season,
            game_date=game_date,
            home_team_id=home_row["TEAM_ABBREVIATION"],
            away_team_id=away_row["TEAM_ABBREVIATION"],
            home_score=int(home_row["PTS"]) if pd.notna(home_row["PTS"]) else None,
            away_score=int(away_row["PTS"]) if pd.notna(away_row["PTS"]) else None,
            home_margin=(int(home_row["PTS"]) - int(away_row["PTS"])) if pd.notna(home_row["PTS"]) else None,
            status="final" if pd.notna(home_row["PTS"]) else "scheduled",
        )
        session.add(game)

        # Pull advanced box score
        try:
            _ingest_box_score(session, game_id, home_row["TEAM_ABBREVIATION"], away_row["TEAM_ABBREVIATION"])
        except Exception as e:
            logger.warning(f"Box score failed for {game_id}: {e}")

        count += 1
        if count % 50 == 0:
            session.commit()
            logger.info(f"  {count}/{len(game_ids)} games ingested...")

    session.commit()
    logger.info(f"✅ Season {season}: {count} new games ingested.")
    return count


def _ingest_box_score(session: Session, game_id: str, home_team: str, away_team: str) -> None:
    """Pull advanced box score for a single game."""
    time.sleep(NBA_API_DELAY)

    try:
        adv = boxscoreadvancedv2.BoxScoreAdvancedV2(game_id=game_id)
        team_adv_df = adv.team_stats.get_data_frame()
        time.sleep(NBA_API_DELAY)

        trad = boxscoretraditionalv2.BoxScoreTraditionalV2(game_id=game_id)
        team_trad_df = trad.team_stats.get_data_frame()

    except Exception as e:
        logger.warning(f"Box score API error for {game_id}: {e}")
        return

    for _, row in team_trad_df.iterrows():
        team_id = row["TEAM_ABBREVIATION"]
        adv_row = team_adv_df[team_adv_df["TEAM_ABBREVIATION"] == team_id]

        stats = TeamGameStats(
            game_id=game_id,
            team_id=team_id,
            is_home=(team_id == home_team),
            pts=row.get("PTS"),
            fgm=row.get("FGM"),
            fga=row.get("FGA"),
            fg3m=row.get("FG3M"),
            fg3a=row.get("FG3A"),
            ftm=row.get("FTM"),
            fta=row.get("FTA"),
            oreb=row.get("OREB"),
            dreb=row.get("DREB"),
            reb=row.get("REB"),
            ast=row.get("AST"),
            stl=row.get("STL"),
            blk=row.get("BLK"),
            tov=row.get("TO"),
            plus_minus=row.get("PLUS_MINUS"),
        )

        if not adv_row.empty:
            ar = adv_row.iloc[0]
            stats.off_rtg = ar.get("OFF_RATING")
            stats.def_rtg = ar.get("DEF_RATING")
            stats.net_rtg = ar.get("NET_RATING")
            stats.pace = ar.get("PACE")
            stats.efg_pct = ar.get("EFG_PCT")
            stats.ts_pct = ar.get("TS_PCT")
            stats.tov_pct = ar.get("TM_TOV_PCT")
            stats.oreb_pct = ar.get("OREB_PCT")

        session.add(stats)


# =============================================================================
# SEASON BULK INGESTION
# =============================================================================

def ingest_historical_seasons(session: Session, num_seasons: int = 10) -> None:
    """Pull last N seasons of data."""
    current_year = datetime.now().year
    current_month = datetime.now().month

    # NBA season starts in October; determine current season
    if current_month >= 10:
        start_year = current_year - num_seasons + 1
    else:
        start_year = current_year - num_seasons

    seasons = []
    for year in range(start_year, current_year + 1):
        seasons.append(f"{year}-{str(year + 1)[-2:]}")

    logger.info(f"Ingesting {len(seasons)} seasons: {seasons[0]} → {seasons[-1]}")

    ingest_teams(session)

    for season in seasons:
        try:
            count = ingest_season_games(session, season)
            logger.info(f"Season {season}: {count} games")
        except Exception as e:
            logger.error(f"Failed on season {season}: {e}")


# =============================================================================
# BETTING LINES INGESTION
# =============================================================================

class OddsAPIClient:
    """The Odds API client for betting lines and movement."""

    BASE_URL = "https://api.the-odds-api.com/v4"

    def __init__(self):
        self.api_key = os.getenv("ODDS_API_KEY")
        if not self.api_key:
            raise ValueError("ODDS_API_KEY not set")
        self.session = requests.Session()
        self.session.params = {"apiKey": self.api_key}

    def get_nba_odds(self, regions: str = "us", markets: str = "spreads,totals,h2h") -> List[Dict]:
        """Get current NBA odds."""
        url = f"{self.BASE_URL}/sports/basketball_nba/odds"
        params = {
            "regions": regions,
            "markets": markets,
            "oddsFormat": "american",
            "dateFormat": "iso",
        }
        resp = self.session.get(url, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def get_historical_odds(self, game_date: str) -> List[Dict]:
        """Get historical odds for a specific date (requires paid plan)."""
        url = f"{self.BASE_URL}/sports/basketball_nba/odds-history"
        params = {
            "regions": "us",
            "markets": "spreads",
            "date": f"{game_date}T12:00:00Z",
        }
        resp = self.session.get(url, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()


def ingest_betting_lines(session: Session) -> None:
    """Pull and store current NBA betting lines."""
    logger.info("Ingesting betting lines...")

    try:
        client = OddsAPIClient()
        odds_data = client.get_nba_odds()
    except Exception as e:
        logger.error(f"Odds API error: {e}")
        return

    for event in odds_data:
        game_id = _find_game_id(session, event)
        if not game_id:
            continue

        for bookmaker in event.get("bookmakers", []):
            book_key = bookmaker["key"]

            spread = None
            total = None
            ml_home = None
            ml_away = None

            for market in bookmaker.get("markets", []):
                if market["key"] == "spreads":
                    for outcome in market["outcomes"]:
                        if outcome["name"] == event["home_team"]:
                            spread = outcome.get("point")
                elif market["key"] == "totals":
                    for outcome in market["outcomes"]:
                        if outcome["name"] == "Over":
                            total = outcome.get("point")
                elif market["key"] == "h2h":
                    for outcome in market["outcomes"]:
                        if outcome["name"] == event["home_team"]:
                            ml_home = outcome.get("price")
                        else:
                            ml_away = outcome.get("price")

            existing = session.query(BettingLine).filter_by(game_id=game_id, sportsbook=book_key).first()
            if existing:
                existing.spread_current = spread
                existing.total_current = total
                existing.ml_home = ml_home
                existing.ml_away = ml_away
                existing.last_updated = datetime.utcnow()
            else:
                line = BettingLine(
                    game_id=game_id,
                    sportsbook=book_key,
                    spread_open=spread,
                    spread_current=spread,
                    total_open=total,
                    total_current=total,
                    ml_home=ml_home,
                    ml_away=ml_away,
                )
                session.add(line)

    session.commit()
    logger.info(f"✅ Betting lines updated for {len(odds_data)} events.")


def _find_game_id(session: Session, event: Dict) -> Optional[str]:
    """Match Odds API event to our game_id by date and teams."""
    try:
        game_date = pd.to_datetime(event["commence_time"]).date()
        home_team_name = event["home_team"]
        away_team_name = event["away_team"]

        # Simple team name matching (could be improved with a mapping dict)
        game = (
            session.query(Game)
            .join(Team, Game.home_team_id == Team.team_id)
            .filter(
                Game.game_date == game_date,
                Team.full_name.contains(home_team_name.split()[-1]),
            )
            .first()
        )
        return game.game_id if game else None
    except Exception:
        return None


# =============================================================================
# INJURY INGESTION
# =============================================================================

def ingest_injuries_espn(session: Session) -> None:
    """Scrape ESPN NBA injury report."""
    logger.info("Ingesting injuries from ESPN...")

    url = "https://www.espn.com/nba/injuries"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; NBABot/1.0)"}

    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        today = date.today()
        count = 0

        # ESPN injury page structure
        injury_tables = soup.find_all("div", class_="ResponsiveTable")

        for table in injury_tables:
            team_header = table.find("span", class_="injuries__teamName")
            if not team_header:
                continue

            team_name = team_header.text.strip()
            team = _fuzzy_match_team(session, team_name)
            if not team:
                continue

            rows = table.find_all("tr", class_="Table__TR")
            for row in rows[1:]:  # Skip header
                cells = row.find_all("td")
                if len(cells) < 4:
                    continue

                player_name = cells[0].text.strip()
                injury_desc = cells[1].text.strip()
                body_part = cells[2].text.strip()
                status = cells[3].text.strip()

                player = session.query(Player).filter(
                    Player.full_name.ilike(f"%{player_name}%"),
                    Player.team_id == team.team_id,
                ).first()

                if not player:
                    continue

                # Check if already reported today
                existing = session.query(InjuryReport).filter_by(
                    player_id=player.player_id,
                    report_date=today,
                ).first()

                if not existing:
                    report = InjuryReport(
                        player_id=player.player_id,
                        team_id=team.team_id,
                        report_date=today,
                        status=status,
                        injury_type=injury_desc,
                        body_part=body_part,
                        source="espn",
                    )
                    session.add(report)
                    count += 1

        session.commit()
        logger.info(f"✅ {count} injury reports ingested.")

    except Exception as e:
        logger.error(f"ESPN injury scrape failed: {e}")


def _fuzzy_match_team(session: Session, name: str) -> Optional[Team]:
    """Match a team name string to a Team record."""
    name = name.lower()
    all_teams = session.query(Team).all()
    for team in all_teams:
        if any(part.lower() in name for part in team.full_name.split()):
            return team
    return None


# =============================================================================
# DAILY UPDATE
# =============================================================================

def run_daily_update(session: Session) -> None:
    """Full daily data update pipeline."""
    logger.info("🔄 Starting daily data update...")

    today = date.today()
    season = _current_season()

    # Pull yesterday's final box scores
    yesterday = today - timedelta(days=1)
    logger.info(f"Pulling scores for {yesterday}...")
    # (would call incremental game ingestion for yesterday's games)

    # Update injury reports
    ingest_injuries_espn(session)

    # Update betting lines
    ingest_betting_lines(session)

    logger.info("✅ Daily update complete.")


def _current_season() -> str:
    now = datetime.now()
    if now.month >= 10:
        return f"{now.year}-{str(now.year + 1)[-2:]}"
    else:
        return f"{now.year - 1}-{str(now.year)[-2:]}"


if __name__ == "__main__":
    session = get_session()
    run_daily_update(session)
    session.close()
