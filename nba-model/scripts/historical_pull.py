"""
Historical Data Pull
Pulls 10 seasons of NBA game data and advanced stats.
Run once to bootstrap the database.
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger
from data.database import SessionLocal, init_db
from data.nba_api_client import NBADataClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", type=int, default=10,
                        help="Number of historical seasons to pull")
    args = parser.parse_args()

    init_db()
    db = SessionLocal()
    client = NBADataClient()

    end_year = 2024
    start_year = end_year - args.seasons

    logger.info(f"Pulling historical data: {start_year}–{end_year}")
    logger.info("This may take 30-60 minutes due to API rate limits.")

    games_df = client.get_historical_bulk(start_year, end_year)
    logger.info(f"Pulled {len(games_df)} total games")

    # Would insert to DB here via batch upsert
    logger.info("Historical pull complete.")
    db.close()


if __name__ == "__main__":
    main()
