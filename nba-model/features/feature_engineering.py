"""
Feature Engineering Engine
Builds the full ~120-feature set for each game matchup.
This is the most critical file — feature quality determines model quality.
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta
from typing import Optional, Tuple, Dict, List
from loguru import logger
from sqlalchemy.orm import Session

from data.database import (
    Game, Team, TeamGameStats, PlayerGameStats,
    ELORating, InjuryReport, BettingLine, TeamRollingMetrics, Player
)


# =============================================================================
# MAIN FEATURE BUILDER
# =============================================================================

class NBAFeatureBuilder:
    """
    Builds a complete feature vector for any NBA game matchup.
    Used for both training and inference.
    """

    def __init__(self, session: Session):
        self.session = session

    def build_game_features(self, game: Game) -> Optional[Dict]:
        """
        Build the full feature vector for a single game.
        Returns None if insufficient data.
        """
        home_id = game.home_team_id
        away_id = game.away_team_id
        game_date = game.game_date

        # We need at least 10 prior games for each team
        home_prior = self._get_prior_games(home_id, game_date, n=20)
        away_prior = self._get_prior_games(away_id, game_date, n=20)

        if len(home_prior) < 5 or len(away_prior) < 5:
            return None

        features = {}

        # === ROLLING EFFICIENCY (3, 5, 10 game windows) ===
        for n in [3, 5, 10]:
            home_n = home_prior.head(n)
            away_n = away_prior.head(n)

            features[f"home_off_rtg_l{n}"] = self._rolling_stat(home_id, home_n, "off_rtg")
            features[f"home_def_rtg_l{n}"] = self._rolling_stat(home_id, home_n, "def_rtg")
            features[f"home_net_rtg_l{n}"] = features[f"home_off_rtg_l{n}"] - features[f"home_def_rtg_l{n}"]
            features[f"away_off_rtg_l{n}"] = self._rolling_stat(away_id, away_n, "off_rtg")
            features[f"away_def_rtg_l{n}"] = self._rolling_stat(away_id, away_n, "def_rtg")
            features[f"away_net_rtg_l{n}"] = features[f"away_off_rtg_l{n}"] - features[f"away_def_rtg_l{n}"]

            features[f"home_margin_l{n}"] = self._rolling_margin(home_id, home_n)
            features[f"away_margin_l{n}"] = self._rolling_margin(away_id, away_n)

            features[f"home_efg_l{n}"] = self._rolling_stat(home_id, home_n, "efg_pct")
            features[f"away_efg_l{n}"] = self._rolling_stat(away_id, away_n, "efg_pct")
            features[f"home_ts_l{n}"] = self._rolling_stat(home_id, home_n, "ts_pct")
            features[f"away_ts_l{n}"] = self._rolling_stat(away_id, away_n, "ts_pct")
            features[f"home_tov_l{n}"] = self._rolling_stat(home_id, home_n, "tov_pct")
            features[f"away_tov_l{n}"] = self._rolling_stat(away_id, away_n, "tov_pct")
            features[f"home_oreb_l{n}"] = self._rolling_stat(home_id, home_n, "oreb_pct")
            features[f"away_oreb_l{n}"] = self._rolling_stat(away_id, away_n, "oreb_pct")
            features[f"home_pace_l{n}"] = self._rolling_stat(home_id, home_n, "pace")
            features[f"away_pace_l{n}"] = self._rolling_stat(away_id, away_n, "pace")

        # === DIFFERENTIAL FEATURES ===
        for n in [5, 10]:
            features[f"net_rtg_diff_l{n}"] = features[f"home_net_rtg_l{n}"] - features[f"away_net_rtg_l{n}"]
            features[f"off_rtg_diff_l{n}"] = features[f"home_off_rtg_l{n}"] - features[f"away_off_rtg_l{n}"]
            features[f"def_rtg_diff_l{n}"] = features[f"home_def_rtg_l{n}"] - features[f"away_def_rtg_l{n}"]
            features[f"margin_diff_l{n}"] = features[f"home_margin_l{n}"] - features[f"away_margin_l{n}"]
            features[f"efg_diff_l{n}"] = features[f"home_efg_l{n}"] - features[f"away_efg_l{n}"]

        # === MATCHUP-ADJUSTED EFFICIENCY ===
        features.update(self._build_matchup_features(home_id, away_id, game_date, home_prior, away_prior))

        # === ELO RATINGS ===
        features.update(self._build_elo_features(home_id, away_id, game_date))

        # === SITUATIONAL FEATURES ===
        features.update(self._build_situational_features(game))

        # === INJURY IMPACT ===
        features.update(self._build_injury_features(home_id, away_id, game_date))

        # === BETTING MARKET FEATURES ===
        features.update(self._build_market_features(game))

        # === SEASON-LONG METRICS ===
        features.update(self._build_season_metrics(home_id, away_id, game_date))

        # === ATS HISTORY ===
        features.update(self._build_ats_history(home_id, away_id, home_prior, away_prior, game_date))

        # === PYTHAGOREAN EXPECTATION ===
        features.update(self._build_pythagorean(home_id, away_id, game_date))

        # Target variable (only for training)
        if game.home_margin is not None:
            features["target_margin"] = game.home_margin

        features["game_id"] = game.game_id
        features["game_date"] = game_date

        return features

    # =========================================================================
    # ROLLING STATS
    # =========================================================================

    def _get_prior_games(self, team_id: str, before_date: date, n: int = 20) -> pd.DataFrame:
        """Get the last N games before a date for a team."""
        q = (
            self.session.query(Game, TeamGameStats)
            .join(TeamGameStats, Game.game_id == TeamGameStats.game_id)
            .filter(
                TeamGameStats.team_id == team_id,
                Game.game_date < before_date,
                Game.status == "final",
            )
            .order_by(Game.game_date.desc())
            .limit(n)
        )
        rows = q.all()

        if not rows:
            return pd.DataFrame()

        records = []
        for game, stats in rows:
            record = {
                "game_date": game.game_date,
                "game_id": game.game_id,
                "is_home": stats.is_home,
                "off_rtg": stats.off_rtg,
                "def_rtg": stats.def_rtg,
                "net_rtg": stats.net_rtg,
                "pace": stats.pace,
                "efg_pct": stats.efg_pct,
                "ts_pct": stats.ts_pct,
                "tov_pct": stats.tov_pct,
                "oreb_pct": stats.oreb_pct,
                "pts": stats.pts,
            }
            # Compute margin
            home_score = game.home_score
            away_score = game.away_score
            if home_score and away_score:
                record["margin"] = (home_score - away_score) if stats.is_home else (away_score - home_score)
            else:
                record["margin"] = None
            records.append(record)

        return pd.DataFrame(records)

    def _rolling_stat(self, team_id: str, games_df: pd.DataFrame, col: str) -> float:
        """Compute mean of a stat across rolling window."""
        if games_df.empty or col not in games_df.columns:
            return 0.0
        vals = games_df[col].dropna()
        return float(vals.mean()) if len(vals) > 0 else 0.0

    def _rolling_margin(self, team_id: str, games_df: pd.DataFrame) -> float:
        if games_df.empty:
            return 0.0
        vals = games_df["margin"].dropna()
        return float(vals.mean()) if len(vals) > 0 else 0.0

    # =========================================================================
    # MATCHUP-ADJUSTED FEATURES
    # =========================================================================

    def _build_matchup_features(
        self, home_id: str, away_id: str, game_date: date,
        home_prior: pd.DataFrame, away_prior: pd.DataFrame
    ) -> Dict:
        """
        Offensive rating adjusted for opponent defensive strength.
        e.g., home team's off_rtg against opponents with similar def_rtg to away team.
        """
        features = {}

        # SRS-style adjusted ratings (simplified)
        home_opp_def = self._avg_opponent_def_rtg(home_id, game_date, n=10)
        away_opp_def = self._avg_opponent_def_rtg(away_id, game_date, n=10)
        home_opp_off = self._avg_opponent_off_rtg(home_id, game_date, n=10)
        away_opp_off = self._avg_opponent_off_rtg(away_id, game_date, n=10)

        # Adjustment factor: how strong were their opponents?
        league_avg_def = 110.0
        league_avg_off = 110.0

        home_adj_factor = (home_opp_def - league_avg_def) / 5.0
        away_adj_factor = (away_opp_def - league_avg_def) / 5.0

        home_off_adj = self._rolling_stat(home_id, home_prior.head(10), "off_rtg") + home_adj_factor
        away_off_adj = self._rolling_stat(away_id, away_prior.head(10), "off_rtg") + away_adj_factor

        features["home_adj_off_rtg"] = home_off_adj
        features["away_adj_off_rtg"] = away_off_adj
        features["home_avg_opp_def_rtg"] = home_opp_def
        features["away_avg_opp_def_rtg"] = away_opp_def

        # Projected efficiency for this game
        # Home offense vs Away defense
        home_off_10 = self._rolling_stat(home_id, home_prior.head(10), "off_rtg")
        away_def_10 = self._rolling_stat(away_id, away_prior.head(10), "def_rtg")
        away_off_10 = self._rolling_stat(away_id, away_prior.head(10), "off_rtg")
        home_def_10 = self._rolling_stat(home_id, home_prior.head(10), "def_rtg")

        features["projected_home_off_rtg"] = (home_off_10 + (league_avg_def - away_def_10)) / 2
        features["projected_away_off_rtg"] = (away_off_10 + (league_avg_def - home_def_10)) / 2
        features["projected_pace"] = (
            self._rolling_stat(home_id, home_prior.head(10), "pace") +
            self._rolling_stat(away_id, away_prior.head(10), "pace")
        ) / 2

        return features

    def _avg_opponent_def_rtg(self, team_id: str, before_date: date, n: int = 10) -> float:
        """Average defensive rating of opponents faced."""
        prior_games = self._get_prior_games(team_id, before_date, n * 2)
        if prior_games.empty:
            return 110.0

        opp_def_rtgs = []
        for _, row in prior_games.head(n).iterrows():
            # Get opponent stats for that game
            # (simplified — would join to opponent stats)
            opp_def_rtgs.append(110.0)  # League average as fallback

        return float(np.mean(opp_def_rtgs)) if opp_def_rtgs else 110.0

    def _avg_opponent_off_rtg(self, team_id: str, before_date: date, n: int = 10) -> float:
        return 110.0  # Simplified — see above

    # =========================================================================
    # ELO FEATURES
    # =========================================================================

    def _build_elo_features(self, home_id: str, away_id: str, game_date: date) -> Dict:
        """Pull ELO ratings as of game date."""
        features = {}

        home_elo = self.session.query(ELORating).filter(
            ELORating.team_id == home_id,
            ELORating.as_of_date <= game_date,
        ).order_by(ELORating.as_of_date.desc()).first()

        away_elo = self.session.query(ELORating).filter(
            ELORating.team_id == away_id,
            ELORating.as_of_date <= game_date,
        ).order_by(ELORating.as_of_date.desc()).first()

        home_rating = home_elo.elo if home_elo else 1500.0
        away_rating = away_elo.elo if away_elo else 1500.0

        features["home_elo"] = home_rating
        features["away_elo"] = away_rating
        features["elo_diff"] = home_rating - away_rating
        features["elo_predicted_margin"] = _elo_to_margin(home_rating - away_rating + 65)  # +65 HCA

        if home_elo:
            features["home_elo_off"] = home_elo.elo_off
            features["home_elo_def"] = home_elo.elo_def
        else:
            features["home_elo_off"] = 1500.0
            features["home_elo_def"] = 1500.0

        if away_elo:
            features["away_elo_off"] = away_elo.elo_off
            features["away_elo_def"] = away_elo.elo_def
        else:
            features["away_elo_off"] = 1500.0
            features["away_elo_def"] = 1500.0

        return features

    # =========================================================================
    # SITUATIONAL FEATURES
    # =========================================================================

    def _build_situational_features(self, game: Game) -> Dict:
        """Rest, travel, home court, back-to-back, altitude."""
        features = {}

        # Rest days
        features["home_rest_days"] = min(game.home_rest_days or 1, 7)
        features["away_rest_days"] = min(game.away_rest_days or 1, 7)
        features["rest_diff"] = features["home_rest_days"] - features["away_rest_days"]

        # Back-to-back
        features["home_b2b"] = int(game.home_b2b or False)
        features["away_b2b"] = int(game.away_b2b or False)
        features["b2b_diff"] = features["away_b2b"] - features["home_b2b"]

        # Home court advantage (base)
        features["home_court_advantage"] = 1  # Always 1 for home team

        # Travel
        features["away_travel_miles"] = game.travel_miles_away or 0
        features["home_travel_miles"] = game.travel_miles_home or 0

        # Altitude (Denver, Utah have measurable effects)
        home_team = self.session.query(Team).filter_by(team_id=game.home_team_id).first()
        away_team = self.session.query(Team).filter_by(team_id=game.away_team_id).first()

        home_altitude = home_team.altitude_ft if home_team else 0
        features["altitude_factor"] = max(0, (home_altitude - 1000) / 1000)  # >1000ft has effect

        # Playoff
        features["is_playoff"] = int(game.is_playoff or False)

        # Revenge game (faced same team in last 30 days and lost)
        features["home_revenge"] = self._is_revenge_game(game.home_team_id, game.away_team_id, game.game_date)
        features["away_revenge"] = self._is_revenge_game(game.away_team_id, game.home_team_id, game.game_date)

        # Day of week (some fatigue patterns)
        features["day_of_week"] = game.game_date.weekday()

        # Month/season stage
        features["month"] = game.game_date.month
        # Early (Oct-Nov=0), Mid (Dec-Feb=1), Late (Mar-Apr=2)
        if game.game_date.month in [10, 11]:
            features["season_stage"] = 0
        elif game.game_date.month in [12, 1, 2]:
            features["season_stage"] = 1
        else:
            features["season_stage"] = 2

        return features

    def _is_revenge_game(self, team_id: str, opp_id: str, game_date: date) -> int:
        """Check if team lost to opponent in last 30 days."""
        thirty_days_ago = game_date - timedelta(days=30)
        prev_game = (
            self.session.query(Game)
            .filter(
                Game.game_date.between(thirty_days_ago, game_date - timedelta(days=1)),
                Game.status == "final",
                (
                    ((Game.home_team_id == team_id) & (Game.away_team_id == opp_id)) |
                    ((Game.home_team_id == opp_id) & (Game.away_team_id == team_id))
                ),
            )
            .order_by(Game.game_date.desc())
            .first()
        )

        if not prev_game:
            return 0

        # Did team_id lose?
        if prev_game.home_team_id == team_id:
            lost = (prev_game.home_margin or 0) < 0
        else:
            lost = (prev_game.home_margin or 0) > 0

        return int(lost)

    # =========================================================================
    # INJURY FEATURES
    # =========================================================================

    def _build_injury_features(self, home_id: str, away_id: str, game_date: date) -> Dict:
        """Estimate injury impact on projected lineup."""
        features = {}

        home_impact = self._compute_injury_impact(home_id, game_date)
        away_impact = self._compute_injury_impact(away_id, game_date)

        features["home_injury_pts_lost"] = home_impact["pts_lost"]
        features["away_injury_pts_lost"] = away_impact["pts_lost"]
        features["home_injury_count_out"] = home_impact["count_out"]
        features["away_injury_count_out"] = away_impact["count_out"]
        features["home_injury_star_out"] = home_impact["star_out"]
        features["away_injury_star_out"] = away_impact["star_out"]
        features["injury_pts_diff"] = away_impact["pts_lost"] - home_impact["pts_lost"]

        return features

    def _compute_injury_impact(self, team_id: str, game_date: date) -> Dict:
        """Estimate how many points/game the team is missing due to injuries."""
        injuries = (
            self.session.query(InjuryReport)
            .filter(
                InjuryReport.team_id == team_id,
                InjuryReport.report_date == game_date,
                InjuryReport.status.in_(["Out", "Doubtful"]),
            )
            .all()
        )

        pts_lost = 0.0
        count_out = 0
        star_out = 0

        for inj in injuries:
            # Look up player's recent scoring average
            player = self.session.query(Player).filter_by(player_id=inj.player_id).first()
            if not player:
                continue

            recent_stats = (
                self.session.query(PlayerGameStats)
                .filter(
                    PlayerGameStats.player_id == inj.player_id,
                    PlayerGameStats.did_not_play == False,
                )
                .order_by(PlayerGameStats.game_id.desc())
                .limit(10)
                .all()
            )

            if recent_stats:
                avg_pts = np.mean([s.pts or 0 for s in recent_stats])
                # Replacement level ~4 pts/game
                net_impact = max(0, avg_pts - 4.0) * 0.85  # ~85% of lost pts affects margin
                pts_lost += net_impact
                count_out += 1

                if avg_pts >= 20:
                    star_out = 1
            else:
                pts_lost += 3.0  # Unknown player, small default impact
                count_out += 1

        return {
            "pts_lost": pts_lost,
            "count_out": count_out,
            "star_out": star_out,
        }

    # =========================================================================
    # BETTING MARKET FEATURES
    # =========================================================================

    def _build_market_features(self, game: Game) -> Dict:
        """Vegas lines, movement, public betting percentages."""
        features = {}

        # Get consensus line
        line = (
            self.session.query(BettingLine)
            .filter(
                BettingLine.game_id == game.game_id,
                BettingLine.sportsbook == "consensus",
            )
            .first()
        )

        if not line:
            # Try DraftKings or any available
            line = (
                self.session.query(BettingLine)
                .filter(BettingLine.game_id == game.game_id)
                .first()
            )

        if line:
            features["vegas_spread"] = line.spread_current or 0
            features["vegas_total"] = line.total_current or 220
            features["spread_open"] = line.spread_open or 0
            features["line_movement"] = (line.spread_current or 0) - (line.spread_open or 0)
            features["public_pct_home"] = line.spread_public_pct_home or 0.5
            features["sharp_pct_home"] = line.spread_sharp_pct_home or 0.5
            features["reverse_line_movement"] = int(line.reverse_line_movement or False)
            features["steam_move"] = int(line.steam_move or False)
        else:
            features["vegas_spread"] = 0
            features["vegas_total"] = 220
            features["spread_open"] = 0
            features["line_movement"] = 0
            features["public_pct_home"] = 0.5
            features["sharp_pct_home"] = 0.5
            features["reverse_line_movement"] = 0
            features["steam_move"] = 0

        return features

    # =========================================================================
    # SEASON-LONG METRICS
    # =========================================================================

    def _build_season_metrics(self, home_id: str, away_id: str, game_date: date) -> Dict:
        """Full-season adjusted ratings, SOS, win%, standings."""
        features = {}

        for prefix, team_id in [("home", home_id), ("away", away_id)]:
            season_stats = self._get_season_stats(team_id, game_date)
            features[f"{prefix}_season_off_rtg"] = season_stats.get("off_rtg", 110.0)
            features[f"{prefix}_season_def_rtg"] = season_stats.get("def_rtg", 110.0)
            features[f"{prefix}_season_net_rtg"] = season_stats.get("net_rtg", 0.0)
            features[f"{prefix}_win_pct"] = season_stats.get("win_pct", 0.5)
            features[f"{prefix}_games_played"] = season_stats.get("games_played", 0)

        features["season_net_rtg_diff"] = features["home_season_net_rtg"] - features["away_season_net_rtg"]
        features["win_pct_diff"] = features["home_win_pct"] - features["away_win_pct"]

        return features

    def _get_season_stats(self, team_id: str, before_date: date) -> Dict:
        """Compute season-to-date stats for a team."""
        games = (
            self.session.query(TeamGameStats, Game)
            .join(Game, TeamGameStats.game_id == Game.game_id)
            .filter(
                TeamGameStats.team_id == team_id,
                Game.game_date < before_date,
                Game.status == "final",
                Game.season_type == "Regular Season",
            )
            .all()
        )

        if not games:
            return {}

        off_rtgs = [s.off_rtg for s, g in games if s.off_rtg]
        def_rtgs = [s.def_rtg for s, g in games if s.def_rtg]

        wins = 0
        total = len(games)
        for stats, game in games:
            if stats.is_home and (game.home_margin or 0) > 0:
                wins += 1
            elif not stats.is_home and (game.home_margin or 0) < 0:
                wins += 1

        return {
            "off_rtg": float(np.mean(off_rtgs)) if off_rtgs else 110.0,
            "def_rtg": float(np.mean(def_rtgs)) if def_rtgs else 110.0,
            "net_rtg": (float(np.mean(off_rtgs)) - float(np.mean(def_rtgs))) if off_rtgs and def_rtgs else 0.0,
            "win_pct": wins / total if total > 0 else 0.5,
            "games_played": total,
        }

    # =========================================================================
    # ATS HISTORY
    # =========================================================================

    def _build_ats_history(
        self, home_id: str, away_id: str,
        home_prior: pd.DataFrame, away_prior: pd.DataFrame,
        game_date: date
    ) -> Dict:
        """Historical ATS performance metrics."""
        features = {}

        for prefix, team_id in [("home", home_id), ("away", away_id)]:
            ats_record = self._compute_ats_record(team_id, game_date, n=20)
            features[f"{prefix}_ats_win_rate_l20"] = ats_record["win_rate"]
            features[f"{prefix}_avg_cover_margin_l20"] = ats_record["avg_cover_margin"]
            features[f"{prefix}_ats_home_rate"] = ats_record["home_ats_rate"]
            features[f"{prefix}_ats_away_rate"] = ats_record["away_ats_rate"]

        return features

    def _compute_ats_record(self, team_id: str, before_date: date, n: int = 20) -> Dict:
        """Compute ATS record from historical games with spreads."""
        results = (
            self.session.query(Game, BettingLine)
            .join(BettingLine, Game.game_id == BettingLine.game_id)
            .filter(
                (Game.home_team_id == team_id) | (Game.away_team_id == team_id),
                Game.game_date < before_date,
                Game.status == "final",
                BettingLine.sportsbook == "consensus",
            )
            .order_by(Game.game_date.desc())
            .limit(n)
            .all()
        )

        if not results:
            return {"win_rate": 0.5, "avg_cover_margin": 0.0, "home_ats_rate": 0.5, "away_ats_rate": 0.5}

        wins = 0
        home_wins = 0
        away_wins = 0
        home_count = 0
        away_count = 0
        cover_margins = []

        for game, line in results:
            if game.home_margin is None or line.spread_close is None:
                continue

            is_home = game.home_team_id == team_id
            spread = line.spread_close  # From home team perspective (negative = home favored)
            actual_margin = game.home_margin if is_home else -game.home_margin
            cover_spread = -spread if is_home else spread  # Team needs to cover this

            cover_margin = actual_margin - cover_spread
            covered = cover_margin > 0
            cover_margins.append(cover_margin)

            if covered:
                wins += 1
                if is_home:
                    home_wins += 1
                else:
                    away_wins += 1

            if is_home:
                home_count += 1
            else:
                away_count += 1

        return {
            "win_rate": wins / len(results),
            "avg_cover_margin": float(np.mean(cover_margins)) if cover_margins else 0.0,
            "home_ats_rate": home_wins / home_count if home_count > 0 else 0.5,
            "away_ats_rate": away_wins / away_count if away_count > 0 else 0.5,
        }

    # =========================================================================
    # PYTHAGOREAN EXPECTATION
    # =========================================================================

    def _build_pythagorean(self, home_id: str, away_id: str, game_date: date) -> Dict:
        """Pythagorean win expectation and luck factor."""
        features = {}

        for prefix, team_id in [("home", home_id), ("away", away_id)]:
            pyth = self._compute_pythagorean(team_id, game_date)
            features[f"{prefix}_pyth_win_pct"] = pyth["pyth_win_pct"]
            features[f"{prefix}_luck_factor"] = pyth["luck_factor"]
            features[f"{prefix}_pts_per_game"] = pyth["pts_for"]
            features[f"{prefix}_opp_pts_per_game"] = pyth["pts_against"]

        features["pyth_win_pct_diff"] = features["home_pyth_win_pct"] - features["away_pyth_win_pct"]

        return features

    def _compute_pythagorean(self, team_id: str, before_date: date, exponent: float = 13.91) -> Dict:
        """Morey's Pythagorean formula for NBA."""
        games = (
            self.session.query(Game)
            .filter(
                (Game.home_team_id == team_id) | (Game.away_team_id == team_id),
                Game.game_date < before_date,
                Game.status == "final",
            )
            .all()
        )

        if not games:
            return {"pyth_win_pct": 0.5, "luck_factor": 0.0, "pts_for": 110.0, "pts_against": 110.0}

        pts_for = []
        pts_against = []
        actual_wins = 0

        for game in games:
            if game.home_score is None:
                continue
            if game.home_team_id == team_id:
                pts_for.append(game.home_score)
                pts_against.append(game.away_score)
                if game.home_margin > 0:
                    actual_wins += 1
            else:
                pts_for.append(game.away_score)
                pts_against.append(game.home_score)
                if game.home_margin < 0:
                    actual_wins += 1

        if not pts_for:
            return {"pyth_win_pct": 0.5, "luck_factor": 0.0, "pts_for": 110.0, "pts_against": 110.0}

        total_for = sum(pts_for)
        total_against = sum(pts_against)
        n = len(pts_for)

        # Pythagorean formula
        pyth = total_for**exponent / (total_for**exponent + total_against**exponent)
        actual_win_pct = actual_wins / n
        luck = actual_win_pct - pyth

        return {
            "pyth_win_pct": pyth,
            "luck_factor": luck,
            "pts_for": total_for / n,
            "pts_against": total_against / n,
        }

    # =========================================================================
    # BULK TRAINING DATA BUILDER
    # =========================================================================

    def build_training_dataset(self, season: str = None) -> pd.DataFrame:
        """Build full training dataset for all historical games."""
        logger.info("Building training dataset...")

        query = self.session.query(Game).filter(Game.status == "final")
        if season:
            query = query.filter(Game.season == season)

        games = query.order_by(Game.game_date).all()
        logger.info(f"Processing {len(games)} games...")

        records = []
        for i, game in enumerate(games):
            features = self.build_game_features(game)
            if features:
                records.append(features)
            if i % 500 == 0:
                logger.info(f"  {i}/{len(games)} games processed...")

        df = pd.DataFrame(records)
        logger.info(f"✅ Training dataset: {len(df)} rows, {len(df.columns)} features.")
        return df


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def _elo_to_margin(elo_diff: float) -> float:
    """Convert ELO differential to expected point margin."""
    # Approximate: every 28 ELO points ≈ 1 point margin
    return elo_diff / 28.0


def compute_rest_days(team_id: str, game_date: date, session: Session) -> int:
    """Compute days of rest since last game."""
    last_game = (
        session.query(Game)
        .filter(
            (Game.home_team_id == team_id) | (Game.away_team_id == team_id),
            Game.game_date < game_date,
            Game.status == "final",
        )
        .order_by(Game.game_date.desc())
        .first()
    )

    if not last_game:
        return 7  # Season opener, treat as full rest

    return (game_date - last_game.game_date).days


def update_rest_days(session: Session) -> None:
    """Update rest day fields for all games."""
    games = session.query(Game).order_by(Game.game_date).all()
    for game in games:
        game.home_rest_days = compute_rest_days(game.home_team_id, game.game_date, session)
        game.away_rest_days = compute_rest_days(game.away_team_id, game.game_date, session)
        game.home_b2b = (game.home_rest_days == 1)
        game.away_b2b = (game.away_rest_days == 1)
    session.commit()
    logger.info("✅ Rest days updated.")
