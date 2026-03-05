"""
Backtest runner script.
Usage:
    python scripts/run_backtest.py --seasons 5 --min-edge 2.5
    python scripts/run_backtest.py --season 2023-24 --min-edge 3.0
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger
from dotenv import load_dotenv

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Run NBA model backtest")
    parser.add_argument("--min-edge", type=float, default=2.5)
    parser.add_argument("--season", type=str, default=None)
    parser.add_argument("--seasons", type=int, default=None)
    parser.add_argument("--kelly", action="store_true", help="Use Kelly sizing")
    args = parser.parse_args()

    from data.database import get_session
    from backtesting.backtest_engine import run_backtest_from_db

    session = get_session()

    seasons = None
    if args.season:
        seasons = [args.season]
    elif args.seasons:
        # Build list of last N seasons
        from datetime import datetime
        year = datetime.now().year
        seasons = []
        for i in range(args.seasons):
            y = year - i
            seasons.append(f"{y-1}-{str(y)[-2:]}")

    report = run_backtest_from_db(session, min_edge=args.min_edge, seasons=seasons)

    if report:
        logger.info(f"Backtest complete: {report.ats_win_rate:.2%} ATS, {report.roi:.2%} ROI")

    session.close()


if __name__ == "__main__":
    main()
