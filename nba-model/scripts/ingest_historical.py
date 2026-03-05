"""
Historical data ingestion script.
Pulls 10 seasons of NBA game logs for model training.

Usage: python scripts/ingest_historical.py --seasons 2014-2025
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.ingest import ingest_full_season
from loguru import logger

SEASONS = [
    "2014-15", "2015-16", "2016-17", "2017-18", "2018-19",
    "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", nargs="+", default=None)
    args = parser.parse_args()
    
    target_seasons = args.seasons or SEASONS
    logger.info(f"Ingesting {len(target_seasons)} seasons: {target_seasons}")
    
    for season in target_seasons:
        try:
            ingest_full_season(season)
        except Exception as e:
            logger.error(f"Failed to ingest {season}: {e}")
    
    logger.info("Historical ingest complete.")
