"""
Enhanced Daily Pipeline v2
============================
Integrates all advanced modules:
- Lineup intelligence (real-time adjusted net ratings)  
- Referee tendencies
- Sharp money detection (steam, RLM, bet splits)
- Prop line monitoring (early injury signal)
- Motivational modeling (stakes, load mgmt, revenge, travel)

Run at 10am ET after injury reports + referee assignments release.
Re-run at 12pm ET after lineup confirmations finalize.

Cron:
  0 10 * * * /path/to/venv/bin/python /path/to/scripts/daily_pipeline_v2.py
  0 12 * * * /path/to/venv/bin/python /path/to/scripts/daily_pipeline_v2.py --lineups-only
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

# Core data
from data.ingest import (
    fetch_todays_games, fetch_injuries, fetch_odds,
    fetch_team_stats, fetch_team_game_logs, fetch_player_stats,
    save_raw
)

# Advanced feature modules
from features.lineup_intelligence import (
    get_lineups_with_fallback,
    compute_game_lineup_features,
)
from features.referee_tendencies import (
    fetch_todays_referee_assignments,
    get_referee_features,
)
from features.sharp_money import (
    fetch_multi_book_lines,
    fetch_action_network_splits,
    build_sharp_money_features,
    LineHistoryTracker,
    LineSnapshot,
)
from features.prop_monitor import (
    fetch_player_props,
    parse_props_to_snapshots,
    PropHistoryTracker,
    get_prop_features,
)
from features.motivational import compute_motivational_features

# Core model
from models.ensemble import NBAEnsemble

PREDICTIONS_DIR = Path(__file__).parent.parent / "predictions"
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

WEBAPP_PUBLIC = Path(__file__).parent.parent / "webapp" / "public"
WEBAPP_PUBLIC.mkdir(parents=True, exist_ok=True)


def run_enhanced_pipeline(lineups_only: bool = False):
    """Execute the full enhanced daily prediction pipeline."""
    run_date = datetime.now().strftime("%Y-%m-%d")
    run_time = datetime.now().strftime("%H:%M ET")
    logger.info(f"=== Enhanced Pipeline v2: {run_date} {run_time} ===")

    # ── 1. TODAY'S SCHEDULE ──────────────────────────────────────────────────
    logger.info("Step 1: Fetching today's schedule...")
    todays_games = fetch_todays_games()
    if todays_games.empty:
        logger.info("No games today. Pipeline complete.")
        _write_no_games(run_date)
        return

    game_list = todays_games.to_dict("records")
    logger.info(f"  {len(game_list)} games today")

    # ── 2. BASE DATA ─────────────────────────────────────────────────────────
    logger.info("Step 2: Fetching base data...")
    season = "2024-25"
    team_stats = fetch_team_stats(season)
    game_logs = fetch_team_game_logs(season)
    player_stats = fetch_player_stats(season)
    injuries = fetch_injuries()
    logger.info(f"  Team stats: {len(team_stats)} teams | "
               f"Game logs: {len(game_logs)} | "
               f"Injuries: {len(injuries)} players")

    # ── 3. LINEUP INTELLIGENCE ───────────────────────────────────────────────
    logger.info("Step 3: Scraping projected lineups...")
    lineups = get_lineups_with_fallback()
    logger.info(f"  Lineups confirmed for {len(lineups)} teams")

    # ── 4. REFEREE ASSIGNMENTS ───────────────────────────────────────────────
    logger.info("Step 4: Fetching referee assignments...")
    ref_assignments = fetch_todays_referee_assignments()
    logger.info(f"  Ref assignments: {len(ref_assignments)} games")

    # ── 5. SHARP MONEY ───────────────────────────────────────────────────────
    logger.info("Step 5: Monitoring sharp money signals...")
    multi_book_odds = fetch_multi_book_lines()
    sharp_trackers: dict[str, LineHistoryTracker] = {}

    # Build initial line snapshots
    for game in multi_book_odds:
        home = game.get("home_team", "")
        away = game.get("away_team", "")
        gid = game.get("id", f"{away}@{home}")

        book_lines = {}
        for bm in game.get("bookmakers", []):
            for market in bm.get("markets", []):
                if market["type"] == "spreads":
                    for outcome in market["outcomes"]:
                        if home.lower() in outcome.get("name", "").lower():
                            book_lines[bm["key"]] = float(outcome.get("point", 0))

        if book_lines:
            snap = LineSnapshot(gid, home, away, datetime.now(), book_lines)
            tracker = sharp_trackers.setdefault(gid, LineHistoryTracker(gid, home, away))
            tracker.add_snapshot(snap)

    # ── 6. PROP MONITORING ───────────────────────────────────────────────────
    logger.info("Step 6: Monitoring player prop lines...")
    prop_tracker = PropHistoryTracker()
    raw_props = fetch_player_props()
    if raw_props:
        prop_snaps = parse_props_to_snapshots(raw_props)
        prop_tracker.add_snapshots(prop_snaps)
        alerts = prop_tracker.detect_alerts()
        if alerts:
            logger.info(f"  ⚠ {len(alerts)} prop alerts detected!")
            for alert in alerts:
                logger.info(f"    {alert.player_name} ({alert.team}): "
                           f"{alert.prop_type} {alert.opening_line:.1f}→{alert.current_line:.1f} "
                           f"[{alert.signal_type}]")

    # ── 7. STANDINGS FOR MOTIVATIONAL MODEL ──────────────────────────────────
    logger.info("Step 7: Loading standings for motivational model...")
    # In production: fetch from NBA Stats API leaguestandings endpoint
    # For now, use empty DataFrame (model handles gracefully)
    import pandas as pd
    standings = pd.DataFrame()

    # ── 8. LOAD MODEL ────────────────────────────────────────────────────────
    logger.info("Step 8: Loading prediction model...")
    try:
        model = NBAEnsemble()
        model.load()
    except Exception as e:
        logger.error(f"Model load failed: {e}. Run training/train_all.py first.")
        return

    # ── 9. GENERATE PREDICTIONS ──────────────────────────────────────────────
    logger.info("Step 9: Generating enhanced predictions...")
    predictions = []
    all_alerts = []

    for game_row in game_list:
        home_team = str(game_row.get("HOME_TEAM_ABBREVIATION", ""))
        away_team = str(game_row.get("VISITOR_TEAM_ABBREVIATION", ""))
        game_id = str(game_row.get("GAME_ID", ""))

        logger.info(f"  Processing: {away_team} @ {home_team}")

        # ── Build advanced feature block ────────────────────────────────────

        # a) Lineup-adjusted features
        lineup_features = compute_game_lineup_features(
            home_team, away_team, lineups, player_stats, team_stats
        )

        # b) Referee features
        home_net = float(team_stats[
            team_stats.get("TEAM_ABBREVIATION", pd.Series()) == home_team
        ]["NET_RATING"].iloc[0]) if not team_stats.empty and "NET_RATING" in team_stats.columns else 0.0
        away_net = float(team_stats[
            team_stats.get("TEAM_ABBREVIATION", pd.Series()) == away_team
        ]["NET_RATING"].iloc[0]) if not team_stats.empty and "NET_RATING" in team_stats.columns else 0.0

        ref_features = get_referee_features(
            game_id, home_team, away_team, ref_assignments,
            home_net, away_net
        )

        # c) Sharp money features
        tracker_key = f"{away_team}@{home_team}"
        sharp_features = build_sharp_money_features(
            game_id, home_team, away_team,
            multi_book_odds,
            bet_splits=fetch_action_network_splits(game_id),
            line_history=sharp_trackers.get(tracker_key),
        )

        # d) Prop features
        prop_features = get_prop_features(
            home_team, away_team, prop_tracker, player_stats
        )

        # e) Motivational features
        motiv_features = compute_motivational_features(
            home_team, away_team, run_date,
            game_logs, standings, player_stats
        )

        # ── Compile adjustment to model spread ──────────────────────────────
        
        # Compute vegas spread
        vegas_spread = _get_vegas_spread(home_team, away_team, multi_book_odds)

        # Get base model prediction
        # (In production, pass enriched feature vector to model.predict_game())
        try:
            # For now, build a simple feature row — in full integration
            # all these new features flow into the model's feature vector
            base_pred = model.predict_game(
                game_features=pd.Series({}),  # Would be full feature row
                vegas_spread=vegas_spread,
                game_id=game_id,
                home_team=home_team,
                away_team=away_team,
                game_date=run_date,
            )
        except Exception as e:
            logger.error(f"Base prediction failed for {game_id}: {e}")
            continue

        # ── Apply advanced adjustments to base spread ────────────────────────
        model_spread = base_pred.model_spread

        # Lineup adjustment (most important)
        lineup_adj = lineup_features.get("lineup_spread_adjustment", 0.0)
        model_spread += lineup_adj * 0.8  # Weight: 80% of lineup signal

        # Referee adjustment
        ref_adj = ref_features.get("ref_spread_shift", 0.0)
        model_spread += ref_adj * 0.5  # Weight: 50% of ref signal

        # Prop signal adjustment
        prop_adj = prop_features.get("prop_net_impact", 0.0)
        model_spread += prop_adj * 0.7  # Weight: 70% of prop signal

        # Motivational adjustment
        stakes_diff = motiv_features.get("stakes_differential", 0.0)
        fatigue_diff = motiv_features.get("fatigue_differential", 0.0)
        motiv_adj = (stakes_diff * 0.5) + (fatigue_diff * 1.5)
        model_spread += motiv_adj * 0.4  # Weight: 40% (noisiest signal)

        # Recalculate edge
        adjusted_edge = round(model_spread - vegas_spread, 2)

        # Sharp money overlay: if sharp signal confirms our direction, boost confidence
        composite_sharp = sharp_features.get("composite_sharp_signal", 0.0)
        sharp_confirms = (
            (composite_sharp > 0.3 and adjusted_edge < 0) or   # Sharp on home, we like home
            (composite_sharp < -0.3 and adjusted_edge > 0)      # Sharp on away, we like away
        )
        sharp_opposes = (
            (composite_sharp > 0.3 and adjusted_edge > 0) or
            (composite_sharp < -0.3 and adjusted_edge < 0)
        )

        # Adjust confidence
        confidence = base_pred.confidence
        if sharp_confirms:
            confidence = min(confidence * 1.15, 0.95)
        if sharp_opposes:
            confidence = confidence * 0.85

        # Final bet flag
        bet_flag = abs(adjusted_edge) >= model.edge_threshold and confidence > 0.55

        # Build enriched prediction output
        prediction = {
            **base_pred.to_dict(),

            # Overrides
            "model_spread": round(model_spread, 2),
            "edge": adjusted_edge,
            "confidence": round(confidence, 4),
            "bet_flag": bet_flag,
            "suggested_bet": (
                f"HOME {vegas_spread:+.1f}" if (bet_flag and adjusted_edge < 0)
                else f"AWAY {-vegas_spread:+.1f}" if (bet_flag and adjusted_edge > 0)
                else "NO BET"
            ),

            # Adjustments breakdown (for transparency)
            "adjustments": {
                "base_model_spread": round(base_pred.model_spread, 2),
                "lineup_adj": round(lineup_adj * 0.8, 3),
                "ref_adj": round(ref_adj * 0.5, 3),
                "prop_adj": round(prop_adj * 0.7, 3),
                "motiv_adj": round(motiv_adj * 0.4, 3),
                "total_adj": round(model_spread - base_pred.model_spread, 3),
            },

            # Advanced features
            "lineup": {
                "home_adj_net_rating": lineup_features.get("home_adj_net_rating"),
                "away_adj_net_rating": lineup_features.get("away_adj_net_rating"),
                "home_stars_out": lineup_features.get("home_stars_out", 0),
                "away_stars_out": lineup_features.get("away_stars_out", 0),
                "spread_adjustment": round(lineup_adj, 3),
            },
            "referee": {
                "ref_names": ref_features.get("ref_names", []),
                "foul_rate": ref_features.get("ref_foul_rate"),
                "pace_impact": ref_features.get("ref_pace_impact"),
                "home_bias": ref_features.get("ref_home_bias"),
                "spread_shift": ref_features.get("ref_spread_shift"),
            },
            "sharp_money": {
                "steam_detected": sharp_features.get("sharp_steam_detected", 0),
                "rlm_detected": sharp_features.get("rlm_detected", 0),
                "line_movement": sharp_features.get("line_movement_total", 0),
                "public_pct_home": sharp_features.get("public_pct_home", 50),
                "money_pct_home": sharp_features.get("money_pct_home", 50),
                "composite_signal": composite_sharp,
                "sharp_confirms": sharp_confirms,
                "pinnacle_line": sharp_features.get("pinnacle_line"),
            },
            "props": {
                "signal_detected": prop_features.get("prop_signal_detected", 0),
                "home_impact": prop_features.get("prop_home_impact", 0),
                "away_impact": prop_features.get("prop_away_impact", 0),
                "alerts_home": prop_features.get("prop_alerts_home", 0),
                "alerts_away": prop_features.get("prop_alerts_away", 0),
            },
            "motivational": {
                "home_stakes": motiv_features.get("home_seeding_stakes"),
                "away_stakes": motiv_features.get("away_seeding_stakes"),
                "home_load_mgmt_risk": motiv_features.get("home_load_mgmt_risk"),
                "away_load_mgmt_risk": motiv_features.get("away_load_mgmt_risk"),
                "revenge_flag_home": motiv_features.get("home_revenge_flag", 0),
                "revenge_flag_away": motiv_features.get("away_revenge_flag", 0),
                "travel_miles": motiv_features.get("away_travel_miles"),
                "home_fatigue": motiv_features.get("home_fatigue_score"),
                "away_fatigue": motiv_features.get("away_fatigue_score"),
                "trap_game_risk": motiv_features.get("away_trap_game_risk", 0),
            },
        }

        predictions.append(prediction)

        # Collect alerts
        if bet_flag:
            all_alerts.append(prediction)

    # ── 10. SAVE OUTPUTS ─────────────────────────────────────────────────────
    logger.info(f"Step 10: Saving {len(predictions)} predictions...")

    # Save by date
    out_path = PREDICTIONS_DIR / f"predictions_{run_date}.json"
    json.dump(predictions, open(out_path, "w"), indent=2)

    # Write latest.json for webapp
    latest = {
        "date": run_date,
        "generated_at": datetime.now().isoformat(),
        "pipeline_version": "2.0",
        "games": predictions,
        "summary": {
            "total_games": len(predictions),
            "value_bets": len(all_alerts),
            "prop_alerts": sum(1 for p in predictions if p["props"]["signal_detected"]),
            "sharp_signals": sum(1 for p in predictions if p["sharp_money"]["steam_detected"] or p["sharp_money"]["rlm_detected"]),
            "ref_known_pct": sum(1 for p in predictions if p["referee"]["ref_names"]) / max(len(predictions), 1),
        }
    }
    json.dump(latest, open(WEBAPP_PUBLIC / "predictions_latest.json", "w"), indent=2)

    # ── 11. SUMMARY LOG ──────────────────────────────────────────────────────
    logger.info("=== Pipeline v2 Complete ===")
    logger.info(f"  Games processed: {len(predictions)}")
    logger.info(f"  Value bets: {len(all_alerts)}")

    for bet in all_alerts:
        adjs = bet.get("adjustments", {})
        sharp = bet.get("sharp_money", {})
        logger.info(
            f"  ★ {bet['away_team']} @ {bet['home_team']} | "
            f"Model: {bet['model_spread']:+.1f} (base: {adjs.get('base_model_spread', 0):+.1f}) | "
            f"Vegas: {bet['vegas_spread']:+.1f} | "
            f"Edge: {bet['edge']:+.1f} | "
            f"Conf: {bet['confidence']:.0%} | "
            f"Sharp: {'✓' if sharp.get('sharp_confirms') else '—'} | "
            f"{bet['suggested_bet']}"
        )


def _get_vegas_spread(home_team: str, away_team: str, odds_data: list) -> float:
    """Extract Vegas spread from odds data."""
    for game in odds_data:
        if (home_team.lower() in game.get("home_team", "").lower() or
                away_team.lower() in game.get("away_team", "").lower()):
            for bm in game.get("bookmakers", []):
                if bm.get("key") in ("pinnacle", "draftkings", "fanduel"):
                    for market in bm.get("markets", []):
                        if market["type"] == "spreads":
                            for outcome in market["outcomes"]:
                                if home_team.lower() in outcome.get("name", "").lower():
                                    return float(outcome.get("point", 0))
    return 0.0


def _write_no_games(run_date: str):
    """Write empty predictions file when no games today."""
    out = {
        "date": run_date,
        "generated_at": datetime.now().isoformat(),
        "games": [],
        "summary": {"total_games": 0, "value_bets": 0},
    }
    json.dump(out, open(WEBAPP_PUBLIC / "predictions_latest.json", "w"), indent=2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--lineups-only", action="store_true",
                       help="Only refresh lineup-dependent features (run at noon)")
    args = parser.parse_args()
    run_enhanced_pipeline(lineups_only=args.lineups_only)
