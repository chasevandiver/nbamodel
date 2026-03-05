"""
Backtesting Engine
Evaluates model performance across historical data.
Reports: ATS win rate, ROI, CLV, calibration, edge breakdown.
"""

import json
import numpy as np
import pandas as pd
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple
from loguru import logger
from dataclasses import dataclass, field, asdict


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class BetResult:
    game_id: str
    game_date: date
    home_team: str
    away_team: str
    bet_side: str            # "home" or "away"
    bet_spread: float        # Spread at time of bet
    close_spread: float      # Closing spread
    actual_margin: float     # Game result (home - away)
    predicted_margin: float
    model_spread: float      # Model's predicted spread
    edge: float              # Model spread - bet spread
    cover_prob: float
    units: float             # Units wagered
    result: str              # "win", "loss", "push"
    profit_units: float      # Profit in units
    clv: float               # Closing line value (close - bet spread)


@dataclass
class BacktestReport:
    season: Optional[str]
    start_date: date
    end_date: date
    min_edge: float

    # Record
    total_games: int = 0
    total_bets: int = 0
    wins: int = 0
    losses: int = 0
    pushes: int = 0

    # Performance
    ats_win_rate: float = 0.0
    roi: float = 0.0
    total_units_wagered: float = 0.0
    total_units_profit: float = 0.0
    avg_edge: float = 0.0
    avg_clv: float = 0.0

    # By edge bucket
    edge_breakdown: Dict = field(default_factory=dict)
    monthly_performance: List[Dict] = field(default_factory=list)
    team_performance: Dict = field(default_factory=dict)
    home_away_split: Dict = field(default_factory=dict)

    # Calibration
    calibration_data: List[Dict] = field(default_factory=list)

    # Max drawdown
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0


# =============================================================================
# BACKTESTING ENGINE
# =============================================================================

class BacktestEngine:
    """
    Simulates historical betting using model predictions.
    Uses standard -110 juice (50/50 win rate = 52.38% breakeven).
    """

    JUICE = -110  # Standard American odds
    BREAKEVEN_RATE = 52.38  # % needed to break even at -110

    def __init__(
        self,
        min_edge: float = 2.5,
        unit_size: float = 1.0,
        kelly_fraction: float = 0.25,
        use_kelly: bool = False,
    ):
        self.min_edge = min_edge
        self.unit_size = unit_size
        self.kelly_fraction = kelly_fraction
        self.use_kelly = use_kelly
        self.results: List[BetResult] = []

    def run(
        self,
        predictions_df: pd.DataFrame,
        actuals_df: pd.DataFrame,
        lines_df: pd.DataFrame,
    ) -> BacktestReport:
        """
        Run full backtest.
        predictions_df: model predictions with columns [game_id, predicted_margin, edge, cover_prob, ...]
        actuals_df: actual results with [game_id, home_margin, game_date, home_team, away_team]
        lines_df: betting lines with [game_id, spread_current, spread_close]
        """
        logger.info(f"Running backtest (min_edge={self.min_edge})...")

        # Merge all data
        df = predictions_df.merge(actuals_df, on="game_id", how="inner")
        df = df.merge(lines_df, on="game_id", how="left")
        df = df.sort_values("game_date")

        report = BacktestReport(
            season=None,
            start_date=df["game_date"].min(),
            end_date=df["game_date"].max(),
            min_edge=self.min_edge,
            total_games=len(df),
        )

        self.results = []

        for _, row in df.iterrows():
            result = self._evaluate_game(row)
            if result:
                self.results.append(result)

        self._compute_metrics(report)
        return report

    def _evaluate_game(self, row: pd.Series) -> Optional[BetResult]:
        """Evaluate a single game prediction."""
        edge = float(row.get("edge", 0.0))
        predicted_margin = float(row.get("predicted_margin", 0.0))
        vegas_spread = float(row.get("spread_current") or row.get("vegas_spread") or 0.0)
        close_spread = float(row.get("spread_close") or vegas_spread)
        actual_margin = float(row.get("home_margin", 0.0))
        cover_prob = float(row.get("home_cover_prob", 0.5))

        # Only bet when edge exceeds threshold
        if abs(edge) < self.min_edge:
            return None

        # Determine bet side
        if edge >= self.min_edge:
            bet_side = "home"
            bet_spread = vegas_spread  # Betting home to cover (negative = home favored)
        else:
            bet_side = "away"
            bet_spread = -vegas_spread
            cover_prob = 1 - cover_prob

        # Unit sizing
        if self.use_kelly:
            from training.ensemble import _kelly_fraction
            kelly = _kelly_fraction(cover_prob, self.JUICE)
            units = max(0.5, min(3.0, kelly * self.kelly_fraction * 100))
        else:
            units = self.unit_size

        # Determine result
        if bet_side == "home":
            # Home wins by more than spread? (spread negative means home favored)
            cover_margin = actual_margin - vegas_spread
        else:
            cover_margin = -(actual_margin + vegas_spread)  # Away covers

        if abs(cover_margin) < 0.01:  # Push (exactly on spread)
            result = "push"
            profit = 0.0
        elif cover_margin > 0:
            result = "win"
            profit = units * (100 / abs(self.JUICE))  # $1 wins $0.909 at -110
        else:
            result = "loss"
            profit = -units

        # CLV (closing line value)
        clv = abs(close_spread) - abs(bet_spread) if bet_side == "home" else abs(bet_spread) - abs(close_spread)

        return BetResult(
            game_id=str(row.get("game_id", "")),
            game_date=row.get("game_date"),
            home_team=str(row.get("home_team_id", "")),
            away_team=str(row.get("away_team_id", "")),
            bet_side=bet_side,
            bet_spread=bet_spread,
            close_spread=close_spread,
            actual_margin=actual_margin,
            predicted_margin=predicted_margin,
            model_spread=predicted_margin,
            edge=edge,
            cover_prob=cover_prob,
            units=units,
            result=result,
            profit_units=profit,
            clv=clv,
        )

    def _compute_metrics(self, report: BacktestReport) -> None:
        """Compute all performance metrics from results."""
        if not self.results:
            logger.warning("No bet results to analyze.")
            return

        bets = self.results
        report.total_bets = len(bets)
        report.wins = sum(1 for b in bets if b.result == "win")
        report.losses = sum(1 for b in bets if b.result == "loss")
        report.pushes = sum(1 for b in bets if b.result == "push")

        non_push = report.wins + report.losses
        report.ats_win_rate = report.wins / non_push if non_push > 0 else 0.0

        report.total_units_wagered = sum(b.units for b in bets)
        report.total_units_profit = sum(b.profit_units for b in bets)
        report.roi = report.total_units_profit / report.total_units_wagered if report.total_units_wagered > 0 else 0.0

        report.avg_edge = float(np.mean([abs(b.edge) for b in bets]))
        report.avg_clv = float(np.mean([b.clv for b in bets]))

        # Drawdown analysis
        cumulative = np.cumsum([b.profit_units for b in bets])
        running_max = np.maximum.accumulate(cumulative)
        drawdown = cumulative - running_max
        report.max_drawdown = float(np.min(drawdown))

        # Sharpe ratio (assuming each bet is a period)
        profits = [b.profit_units for b in bets]
        if len(profits) > 1 and np.std(profits) > 0:
            report.sharpe_ratio = float(np.mean(profits) / np.std(profits) * np.sqrt(252))

        # === Edge Breakdown ===
        report.edge_breakdown = self._edge_breakdown(bets)

        # === Monthly Performance ===
        report.monthly_performance = self._monthly_breakdown(bets)

        # === Calibration ===
        report.calibration_data = self._calibration_analysis(bets)

        # === Home/Away Split ===
        home_bets = [b for b in bets if b.bet_side == "home"]
        away_bets = [b for b in bets if b.bet_side == "away"]
        report.home_away_split = {
            "home": self._mini_stats(home_bets),
            "away": self._mini_stats(away_bets),
        }

    def _edge_breakdown(self, bets: List[BetResult]) -> Dict:
        """Performance by edge size bucket."""
        buckets = [
            ("2.5-3.5", 2.5, 3.5),
            ("3.5-5.0", 3.5, 5.0),
            ("5.0-7.0", 5.0, 7.0),
            ("7.0+", 7.0, 999),
        ]
        breakdown = {}
        for label, low, high in buckets:
            bucket_bets = [b for b in bets if low <= abs(b.edge) < high]
            breakdown[label] = self._mini_stats(bucket_bets)
        return breakdown

    def _monthly_breakdown(self, bets: List[BetResult]) -> List[Dict]:
        """Monthly performance summary."""
        if not bets:
            return []

        df = pd.DataFrame([asdict(b) for b in bets])
        df["game_date"] = pd.to_datetime(df["game_date"])
        df["month"] = df["game_date"].dt.to_period("M")

        monthly = []
        for period, group in df.groupby("month"):
            wins = (group["result"] == "win").sum()
            losses = (group["result"] == "loss").sum()
            profit = group["profit_units"].sum()
            monthly.append({
                "month": str(period),
                "bets": len(group),
                "wins": int(wins),
                "losses": int(losses),
                "win_rate": wins / max(wins + losses, 1),
                "profit": round(profit, 2),
            })

        return monthly

    def _calibration_analysis(self, bets: List[BetResult]) -> List[Dict]:
        """Calibration: predicted win prob vs actual win rate by bucket."""
        buckets = [(i/10, (i+1)/10) for i in range(5, 10)]
        calibration = []

        for low, high in buckets:
            bucket_bets = [b for b in bets if low <= b.cover_prob < high]
            if not bucket_bets:
                continue
            actual_rate = sum(1 for b in bucket_bets if b.result == "win") / len(bucket_bets)
            calibration.append({
                "predicted_prob": (low + high) / 2,
                "actual_win_rate": actual_rate,
                "n": len(bucket_bets),
            })

        return calibration

    def _mini_stats(self, bets: List[BetResult]) -> Dict:
        """Compact stats for a subset of bets."""
        if not bets:
            return {"n": 0, "win_rate": 0, "roi": 0, "profit": 0}
        wins = sum(1 for b in bets if b.result == "win")
        losses = sum(1 for b in bets if b.result == "loss")
        profit = sum(b.profit_units for b in bets)
        wagered = sum(b.units for b in bets)
        return {
            "n": len(bets),
            "record": f"{wins}-{losses}",
            "win_rate": round(wins / max(wins + losses, 1), 4),
            "roi": round(profit / wagered if wagered > 0 else 0, 4),
            "profit": round(profit, 2),
            "avg_edge": round(np.mean([abs(b.edge) for b in bets]), 2),
            "avg_clv": round(np.mean([b.clv for b in bets]), 2),
        }

    def print_summary(self, report: BacktestReport) -> None:
        """Print a formatted backtest summary."""
        print("\n" + "="*60)
        print("📊 BACKTEST RESULTS")
        print("="*60)
        print(f"Period:       {report.start_date} → {report.end_date}")
        print(f"Min Edge:     {report.min_edge} pts")
        print(f"Total Games:  {report.total_games}")
        print(f"Total Bets:   {report.total_bets}")
        print(f"\n🎯 Performance:")
        print(f"  Record:     {report.wins}-{report.losses}-{report.pushes}")
        print(f"  ATS Rate:   {report.ats_win_rate:.2%}")
        print(f"  ROI:        {report.roi:.2%}")
        print(f"  Profit:     {report.total_units_profit:+.2f} units")
        print(f"\n📈 Quality Metrics:")
        print(f"  Avg Edge:   {report.avg_edge:.2f} pts")
        print(f"  Avg CLV:    {report.avg_clv:.2f} pts")
        print(f"  Sharpe:     {report.sharpe_ratio:.2f}")
        print(f"  Max DD:     {report.max_drawdown:.2f} units")
        print(f"\n📦 By Edge Size:")
        for bucket, stats in report.edge_breakdown.items():
            print(f"  {bucket:>10}: {stats.get('record','0-0')} | "
                  f"Win%: {stats.get('win_rate',0):.1%} | "
                  f"ROI: {stats.get('roi',0):.1%}")
        print("="*60 + "\n")

    def save_report(self, report: BacktestReport, path: str) -> None:
        """Save report to JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Convert dates to strings for JSON serialization
        report_dict = asdict(report)
        for key in ["start_date", "end_date"]:
            if isinstance(report_dict.get(key), date):
                report_dict[key] = str(report_dict[key])

        for item in report_dict.get("monthly_performance", []):
            pass  # Already strings

        with open(path, "w") as f:
            json.dump(report_dict, f, indent=2, default=str)

        logger.info(f"✅ Backtest report saved to {path}")


import os

# =============================================================================
# STANDALONE RUNNER
# =============================================================================

def run_backtest_from_db(
    session,
    min_edge: float = 2.5,
    seasons: Optional[List[str]] = None,
) -> BacktestReport:
    """Load data from DB and run full backtest."""
    from data.database import Game, BettingLine, Prediction

    query = session.query(
        Prediction.game_id,
        Prediction.predicted_margin,
        Prediction.lgbm_margin,
        Prediction.lstm_margin,
        Prediction.elo_margin,
        Prediction.home_cover_prob,
        Prediction.edge,
        Prediction.vegas_spread,
        Game.home_margin,
        Game.game_date,
        Game.home_team_id,
        Game.away_team_id,
        BettingLine.spread_current,
        BettingLine.spread_close,
    ).join(Game, Prediction.game_id == Game.game_id).outerjoin(
        BettingLine, (BettingLine.game_id == Game.game_id) & (BettingLine.sportsbook == "consensus")
    ).filter(Game.status == "final")

    if seasons:
        query = query.filter(Game.season.in_(seasons))

    rows = query.all()
    if not rows:
        logger.warning("No prediction/game data found for backtest.")
        return None

    df = pd.DataFrame(rows, columns=[
        "game_id", "predicted_margin", "lgbm_margin", "lstm_margin", "elo_margin",
        "home_cover_prob", "edge", "vegas_spread",
        "home_margin", "game_date", "home_team_id", "away_team_id",
        "spread_current", "spread_close",
    ])

    engine = BacktestEngine(min_edge=min_edge)
    report = engine.run(
        predictions_df=df[["game_id", "predicted_margin", "edge", "home_cover_prob", "vegas_spread"]],
        actuals_df=df[["game_id", "home_margin", "game_date", "home_team_id", "away_team_id"]],
        lines_df=df[["game_id", "spread_current", "spread_close"]],
    )

    engine.print_summary(report)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    engine.save_report(report, f"backtesting/reports/backtest_{timestamp}.json")

    return report


if __name__ == "__main__":
    from data.database import get_session
    session = get_session()
    run_backtest_from_db(session, min_edge=2.5)
    session.close()
