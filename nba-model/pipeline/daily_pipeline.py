"""
Daily Automated Pipeline
Runs every morning: data update → ELO update → predictions → publish.
Can be run standalone or via Airflow.
"""

import os
import sys
import time
from datetime import date, datetime, timedelta
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# Configure logging
logger.add(
    "logs/pipeline_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="30 days",
    level="INFO",
)


class DailyPipeline:
    """
    Orchestrates the full daily NBA model pipeline.
    Steps: update data → compute features → update ELO → predict → notify
    """

    def __init__(self):
        self.session = None
        self.start_time = None
        self.steps_completed = []
        self.errors = []

    def run(self) -> bool:
        """Execute full pipeline. Returns True on success."""
        self.start_time = datetime.utcnow()
        today = date.today()
        logger.info(f"🏀 NBA Pipeline starting for {today}")

        try:
            self._step("initialize", self._initialize)
            self._step("update_data", self._update_data)
            self._step("update_rest_days", self._update_rest_days)
            self._step("update_elo", self._update_elo)
            self._step("generate_predictions", self._generate_predictions)
            self._step("update_yesterdays_results", self._update_results)
            self._step("send_notifications", self._send_notifications)

            elapsed = (datetime.utcnow() - self.start_time).seconds
            logger.info(f"✅ Pipeline complete in {elapsed}s. Steps: {self.steps_completed}")
            return True

        except Exception as e:
            logger.error(f"❌ Pipeline failed: {e}")
            self.errors.append(str(e))
            self._send_error_notification(str(e))
            return False

        finally:
            if self.session:
                self.session.close()

    def _step(self, name: str, fn) -> None:
        """Execute a pipeline step with logging."""
        logger.info(f"  ▶ Step: {name}")
        start = time.time()
        fn()
        elapsed = time.time() - start
        self.steps_completed.append(f"{name}({elapsed:.1f}s)")
        logger.info(f"  ✅ {name} done ({elapsed:.1f}s)")

    def _initialize(self):
        """Initialize DB session and connections."""
        from data.database import get_session
        self.session = get_session()

    def _update_data(self):
        """Pull latest game data and injury reports."""
        from data.ingestion import run_daily_update
        run_daily_update(self.session)

    def _update_rest_days(self):
        """Recompute rest days for upcoming games."""
        from features.feature_engineering import update_rest_days
        update_rest_days(self.session)

    def _update_elo(self):
        """Update ELO ratings with latest games."""
        from training.elo_model import ELOSystem
        elo = ELOSystem(self.session)
        elo.process_all_games(save_snapshots=True)

    def _generate_predictions(self):
        """Generate predictions for today and tomorrow's games."""
        from predictions.predictor import run_daily_predictions

        today_path = run_daily_predictions()
        if today_path:
            logger.info(f"  Picks saved to {today_path}")

    def _update_results(self):
        """Mark yesterday's predictions as won/lost."""
        yesterday = date.today() - timedelta(days=1)
        self._settle_bets(yesterday)

    def _settle_bets(self, target_date: date):
        """Update prediction outcomes for completed games."""
        from data.database import Game, Prediction, BettingLine

        completed_games = (
            self.session.query(Game)
            .filter(Game.game_date == target_date, Game.status == "final")
            .all()
        )

        settled = 0
        for game in completed_games:
            pred = self.session.query(Prediction).filter_by(game_id=game.game_id).first()
            if not pred or pred.bet_won is not None:
                continue

            if game.home_margin is None:
                continue

            line = (
                self.session.query(BettingLine)
                .filter_by(game_id=game.game_id, sportsbook="consensus")
                .first()
            )
            if not line or line.spread_close is None:
                continue

            # Did the predicted side cover?
            vegas_spread = line.spread_close
            actual_margin = game.home_margin

            if pred.recommended_side == "home":
                cover_margin = actual_margin - vegas_spread
            elif pred.recommended_side == "away":
                cover_margin = -(actual_margin + vegas_spread)
            else:
                continue

            pred.home_covered = actual_margin > vegas_spread
            pred.bet_won = cover_margin > 0 if abs(cover_margin) > 0.01 else None  # None = push
            pred.clv = (line.spread_close or 0) - (pred.vegas_spread or 0)

            settled += 1

        self.session.commit()
        logger.info(f"  Settled {settled} bets for {target_date}")

    def _send_notifications(self):
        """Send picks to Slack/Telegram if configured."""
        import json
        from pathlib import Path

        today = date.today()
        picks_path = f"predictions/output/picks_{today}.csv"

        if not Path(picks_path).exists():
            return

        import pandas as pd
        picks_df = pd.read_csv(picks_path)
        recommended = picks_df[picks_df.get("is_recommended", False) == True] if "is_recommended" in picks_df.columns else pd.DataFrame()

        if recommended.empty:
            self._notify("📊 NBA Model: No bets today.")
            return

        lines = [f"🏀 NBA Picks — {today}"]
        for _, row in recommended.iterrows():
            side = str(row.get("recommended_side", "")).upper()
            team = row.get("home_team") if side == "HOME" else row.get("away_team")
            edge = row.get("edge", 0)
            units = row.get("suggested_units", 1)
            lines.append(f"  ✅ {team} ({side}) | Edge: {edge:+.1f}pts | {units}u")

        message = "\n".join(lines)
        self._notify(message)

    def _notify(self, message: str):
        """Send notification via Slack webhook."""
        import requests
        webhook = os.getenv("SLACK_WEBHOOK_URL")
        if not webhook:
            logger.info(f"[Notification skipped — no webhook] {message}")
            return

        try:
            requests.post(webhook, json={"text": message}, timeout=5)
        except Exception as e:
            logger.warning(f"Slack notification failed: {e}")

    def _send_error_notification(self, error: str):
        """Alert on pipeline failure."""
        self._notify(f"❌ NBA Pipeline FAILED: {error}")


# =============================================================================
# AIRFLOW DAG (optional)
# =============================================================================

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    from airflow.utils.dates import days_ago

    with DAG(
        dag_id="nba_daily_pipeline",
        description="Daily NBA prediction model pipeline",
        schedule_interval="0 9 * * *",  # 9 AM ET daily
        start_date=days_ago(1),
        catchup=False,
        tags=["nba", "betting", "ml"],
    ) as dag:

        def _run_pipeline():
            pipeline = DailyPipeline()
            success = pipeline.run()
            if not success:
                raise ValueError("Pipeline failed")

        run_task = PythonOperator(
            task_id="run_daily_pipeline",
            python_callable=_run_pipeline,
        )

except ImportError:
    pass  # Airflow not installed — that's fine


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    pipeline = DailyPipeline()
    success = pipeline.run()
    sys.exit(0 if success else 1)
