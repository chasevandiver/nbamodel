"""
Backtesting Engine — NBA ATS Model
Evaluates historical ATS performance, ROI, CLV, and calibration.
"""
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

BACKTEST_DIR = Path(__file__).parent / "reports"
BACKTEST_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class BacktestResult:
    """Single game backtest result."""
    game_id: str
    game_date: str
    home_team: str
    away_team: str
    actual_margin: float
    model_spread: float
    vegas_spread: float
    closing_line: float
    edge: float
    confidence: float
    bet_placed: bool
    bet_side: str  # "HOME" or "AWAY"
    
    # Computed
    covered: Optional[bool] = None  # True if our bet won
    clv: Optional[float] = None     # Closing Line Value
    
    def compute_result(self):
        """Compute ATS result and CLV."""
        if self.bet_placed:
            if self.bet_side == "HOME":
                self.covered = (self.actual_margin + self.vegas_spread) > 0
            else:
                self.covered = (self.actual_margin + self.vegas_spread) < 0
        
        # CLV = difference between our line and the closing line
        self.clv = self.model_spread - self.closing_line
        return self


class BacktestEngine:
    """
    Simulates historical betting performance.
    Assumes -110 juice (standard US sports betting).
    """
    JUICE = -110  # Standard vig
    UNIT_SIZE = 1.0  # 1 unit per bet
    
    def __init__(self, edge_threshold: float = 2.5, min_confidence: float = 0.55,
                 max_bets_per_day: int = 5):
        self.edge_threshold = edge_threshold
        self.min_confidence = min_confidence
        self.max_bets_per_day = max_bets_per_day
        self.results: list = []
    
    def calculate_payout(self) -> float:
        """Calculate payout multiplier at -110 juice."""
        # Bet 1.1 units to win 1 unit (standard -110)
        return 1.0 / 1.1
    
    def run(self, predictions_df: pd.DataFrame) -> dict:
        """
        Run backtest on a DataFrame of predictions with actual results.
        
        Required columns:
        - game_id, game_date, home_team, away_team
        - actual_margin, model_spread, vegas_spread, closing_line
        - edge, confidence, suggested_bet
        """
        logger.info(f"Running backtest on {len(predictions_df)} games...")
        
        self.results = []
        for _, row in predictions_df.iterrows():
            edge = row.get("edge", 0)
            conf = row.get("confidence", 0)
            bet_placed = (abs(edge) >= self.edge_threshold and conf >= self.min_confidence)
            
            bet_side = "HOME" if edge > 0 else "AWAY"
            
            result = BacktestResult(
                game_id=str(row.get("game_id", "")),
                game_date=str(row.get("game_date", "")),
                home_team=str(row.get("home_team", "")),
                away_team=str(row.get("away_team", "")),
                actual_margin=float(row.get("actual_margin", 0)),
                model_spread=float(row.get("model_spread", 0)),
                vegas_spread=float(row.get("vegas_spread", 0)),
                closing_line=float(row.get("closing_line", row.get("vegas_spread", 0))),
                edge=float(edge),
                confidence=float(conf),
                bet_placed=bet_placed,
                bet_side=bet_side,
            )
            result.compute_result()
            self.results.append(result)
        
        return self.compute_stats()
    
    def compute_stats(self) -> dict:
        """Compute comprehensive performance statistics."""
        all_bets = [r for r in self.results if r.bet_placed]
        if not all_bets:
            logger.warning("No bets placed in backtest period.")
            return {}
        
        wins = [r for r in all_bets if r.covered]
        losses = [r for r in all_bets if not r.covered]
        
        n_bets = len(all_bets)
        n_wins = len(wins)
        n_losses = len(losses)
        win_rate = n_wins / n_bets if n_bets > 0 else 0
        
        # ROI at -110 juice
        payout = self.calculate_payout()
        profit = n_wins * payout - n_losses * 1.0
        roi = profit / n_bets if n_bets > 0 else 0
        
        # CLV analysis
        clvs = [r.clv for r in all_bets if r.clv is not None]
        avg_clv = np.mean(clvs) if clvs else 0
        
        # Edge bucket analysis
        edge_buckets = {}
        for threshold in [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
            bucket = [r for r in all_bets if abs(r.edge) >= threshold]
            if bucket:
                b_wins = sum(1 for r in bucket if r.covered)
                edge_buckets[f"edge_{threshold}+"] = {
                    "n_bets": len(bucket),
                    "win_rate": round(b_wins / len(bucket), 4),
                    "roi": round((b_wins * payout - (len(bucket) - b_wins)) / len(bucket), 4),
                }
        
        # Monthly breakdown
        results_df = pd.DataFrame([asdict(r) for r in all_bets])
        results_df["game_date"] = pd.to_datetime(results_df["game_date"], errors="coerce")
        monthly = {}
        if "game_date" in results_df.columns:
            results_df["month"] = results_df["game_date"].dt.to_period("M").astype(str)
            for month, grp in results_df.groupby("month"):
                m_wins = grp["covered"].sum()
                m_bets = len(grp)
                monthly[month] = {
                    "bets": m_bets,
                    "wins": int(m_wins),
                    "win_rate": round(m_wins / m_bets, 4) if m_bets > 0 else 0,
                }
        
        # Calibration: are high-confidence bets actually winning more?
        high_conf_bets = [r for r in all_bets if r.confidence > 0.7]
        low_conf_bets = [r for r in all_bets if r.confidence <= 0.7]
        
        stats = {
            "summary": {
                "total_bets": n_bets,
                "wins": n_wins,
                "losses": n_losses,
                "win_rate": round(win_rate, 4),
                "roi": round(roi, 4),
                "profit_units": round(profit, 3),
                "avg_edge": round(np.mean([abs(r.edge) for r in all_bets]), 3),
                "avg_clv": round(avg_clv, 3),
                "avg_confidence": round(np.mean([r.confidence for r in all_bets]), 4),
            },
            "edge_buckets": edge_buckets,
            "monthly": monthly,
            "calibration": {
                "high_confidence_wr": round(
                    sum(1 for r in high_conf_bets if r.covered) / len(high_conf_bets), 4
                ) if high_conf_bets else 0,
                "low_confidence_wr": round(
                    sum(1 for r in low_conf_bets if r.covered) / len(low_conf_bets), 4
                ) if low_conf_bets else 0,
            },
            "meta": {
                "edge_threshold": self.edge_threshold,
                "min_confidence": self.min_confidence,
                "backtest_date": datetime.now().isoformat(),
            }
        }
        
        logger.info("=== BACKTEST RESULTS ===")
        s = stats["summary"]
        logger.info(f"  Bets: {s['total_bets']} | W-L: {s['wins']}-{s['losses']}")
        logger.info(f"  ATS Win Rate: {s['win_rate']:.1%}")
        logger.info(f"  ROI: {s['roi']:.1%}")
        logger.info(f"  Avg Edge: {s['avg_edge']:.2f} pts")
        logger.info(f"  Avg CLV: {s['avg_clv']:.2f} pts")
        
        return stats
    
    def save_report(self, stats: dict, filename: str = None):
        if not filename:
            filename = f"backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        path = BACKTEST_DIR / filename
        json.dump(stats, open(path, "w"), indent=2)
        logger.info(f"Report saved to {path}")
        return path
    
    def to_dataframe(self) -> pd.DataFrame:
        """Return all results as a DataFrame."""
        return pd.DataFrame([asdict(r) for r in self.results])


def generate_demo_backtest():
    """Generate a demo backtest with synthetic data for illustration."""
    np.random.seed(42)
    n = 500
    
    # Simulate a model with ~55% ATS win rate
    vegas_spreads = np.random.choice([-8, -6, -4.5, -3, -1, 1, 3, 4.5, 6, 8], n)
    # Model has slight edge
    model_spreads = vegas_spreads + np.random.normal(0, 2, n)
    edges = model_spreads - vegas_spreads
    # Actual margins slightly correlate with model
    actual_margins = model_spreads + np.random.normal(0, 11, n)
    
    df = pd.DataFrame({
        "game_id": [f"demo_{i:04d}" for i in range(n)],
        "game_date": pd.date_range("2023-10-01", periods=n, freq="D"),
        "home_team": np.random.choice(["LAL", "BOS", "GSW", "MIA", "DEN"], n),
        "away_team": np.random.choice(["NYK", "PHX", "MIL", "PHI", "SAS"], n),
        "actual_margin": actual_margins,
        "model_spread": model_spreads,
        "vegas_spread": vegas_spreads,
        "closing_line": vegas_spreads + np.random.normal(0, 0.5, n),
        "edge": edges,
        "confidence": np.clip(np.random.normal(0.6, 0.1, n), 0.4, 0.9),
        "suggested_bet": np.where(edges > 0, "HOME", "AWAY"),
    })
    
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=str, default="2022")
    parser.add_argument("--end", type=str, default="2025")
    parser.add_argument("--threshold", type=float, default=2.5)
    parser.add_argument("--demo", action="store_true", help="Run demo with synthetic data")
    args = parser.parse_args()
    
    engine = BacktestEngine(edge_threshold=args.threshold)
    
    if args.demo:
        logger.info("Running DEMO backtest with synthetic data...")
        df = generate_demo_backtest()
    else:
        pred_path = Path(__file__).parent.parent / "predictions" / "historical_predictions.parquet"
        if not pred_path.exists():
            logger.error(f"No predictions found at {pred_path}. Use --demo to run with synthetic data.")
            exit(1)
        df = pd.read_parquet(pred_path)
    
    stats = engine.run(df)
    engine.save_report(stats)
    results_df = engine.to_dataframe()
    results_df.to_parquet(BACKTEST_DIR / "backtest_results.parquet", index=False)
