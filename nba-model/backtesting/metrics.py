"""
Backtesting Performance Metrics
"""

import pandas as pd
import numpy as np
from scipy.stats import binom
from loguru import logger


JUICE = -110   # Standard vig


def ats_payout(won: bool, units: float = 1.0) -> float:
    """Return P&L for a bet at -110 juice."""
    return units * (100/110) if won else -units


class BacktestMetrics:

    @staticmethod
    def compute(results: pd.DataFrame) -> dict:
        """Compute full suite of metrics from backtest results."""
        bets = results[results["recommended_bet"] != "NO_BET"].copy()

        if bets.empty:
            return {"total_bets": 0, "ats_win_rate": 0.5, "roi": 0, "ats_record": "0-0"}

        won = bets["bet_won"].sum()
        lost = len(bets) - won
        win_rate = won / len(bets)

        # ROI at -110
        pnl = bets.apply(lambda r: ats_payout(r["bet_won"], r.get("suggested_units", 1.0)), axis=1)
        total_wagered = bets.get("suggested_units", pd.Series(np.ones(len(bets)))).sum()
        roi = pnl.sum() / total_wagered if total_wagered > 0 else 0

        # Statistical significance
        p_value = binom.sf(won - 1, len(bets), 0.5238)  # vs break-even at -110

        # Closing Line Value
        avg_clv = bets["clv"].mean() if "clv" in bets else 0

        # Performance by edge size
        by_edge = {}
        for min_edge in [1.5, 2.0, 2.5, 3.0, 4.0]:
            edge_bets = bets[bets["edge"].abs() >= min_edge]
            if len(edge_bets) > 0:
                edge_won = edge_bets["bet_won"].sum()
                by_edge[f"edge_{min_edge}"] = {
                    "n": len(edge_bets),
                    "win_rate": edge_won / len(edge_bets),
                    "roi": edge_bets.apply(
                        lambda r: ats_payout(r["bet_won"], 1.0), axis=1
                    ).sum() / len(edge_bets),
                }

        # By season
        by_season = {}
        if "test_season" in bets.columns:
            for season, group in bets.groupby("test_season"):
                s_won = group["bet_won"].sum()
                by_season[season] = {
                    "n": len(group),
                    "win_rate": s_won / len(group),
                    "roi": group.apply(lambda r: ats_payout(r["bet_won"], 1.0), axis=1).sum() / len(group),
                }

        return {
            "total_bets": len(bets),
            "wins": int(won),
            "losses": int(lost),
            "ats_win_rate": win_rate,
            "ats_record": f"{int(won)}-{int(lost)}",
            "roi": roi,
            "total_pnl_units": round(pnl.sum(), 2),
            "avg_clv": round(avg_clv, 3),
            "p_value": round(p_value, 4),
            "is_significant": p_value < 0.05,
            "by_edge": by_edge,
            "by_season": by_season,
        }

    @staticmethod
    def print_summary(metrics: dict):
        logger.info(f"Total bets:     {metrics['total_bets']}")
        logger.info(f"ATS record:     {metrics['ats_record']}")
        logger.info(f"ATS win rate:   {metrics['ats_win_rate']:.1%}")
        logger.info(f"ROI:            {metrics['roi']:.2%}")
        logger.info(f"Total P&L:      {metrics['total_pnl_units']:+.1f} units")
        logger.info(f"Avg CLV:        {metrics['avg_clv']:+.3f}")
        logger.info(f"P-value:        {metrics['p_value']:.4f} {'✓ SIGNIFICANT' if metrics['is_significant'] else ''}")
        logger.info("")
        logger.info("By edge size:")
        for edge_key, edge_data in metrics.get("by_edge", {}).items():
            logger.info(f"  {edge_key}: n={edge_data['n']}, "
                        f"win={edge_data['win_rate']:.1%}, ROI={edge_data['roi']:.2%}")
        logger.info("")
        logger.info("By season:")
        for season, season_data in metrics.get("by_season", {}).items():
            logger.info(f"  {season}: n={season_data['n']}, "
                        f"win={season_data['win_rate']:.1%}, ROI={season_data['roi']:.2%}")
