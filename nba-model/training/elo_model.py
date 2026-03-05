"""
Bayesian ELO Rating System for NBA Teams
- Separate offensive and defensive ELO components
- Margin-of-victory adjustment
- Season regression to mean
- Home court adjustment
"""

import numpy as np
import pandas as pd
from datetime import date
from typing import Dict, Optional, Tuple
from loguru import logger
from sqlalchemy.orm import Session

from data.database import Game, ELORating, Team, get_session


# =============================================================================
# ELO CONSTANTS
# =============================================================================

INITIAL_ELO = 1500.0
K_FACTOR = 20.0           # Base K factor
K_FACTOR_PLAYOFF = 10.0   # Lower K in playoffs (more information, less adjustment)
HOME_COURT_ADVANTAGE = 65  # ELO points (≈ ~2.3 pts)
MOV_MULTIPLIER = 1.0       # Margin of victory multiplier
SEASON_REGRESS = 0.75      # Regress (1-0.75)=25% toward mean each season
AUTOCORRELATION = 0.5      # For offensive/defensive split


# =============================================================================
# ELO CORE MATH
# =============================================================================

def elo_win_probability(rating_a: float, rating_b: float) -> float:
    """Expected win probability for team A vs team B."""
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def elo_predicted_margin(home_elo: float, away_elo: float, hca: float = HOME_COURT_ADVANTAGE) -> float:
    """Convert ELO difference to expected margin (from home perspective)."""
    elo_diff = home_elo - away_elo + hca
    return elo_diff / 28.0  # ~28 ELO pts = 1 pt margin (calibrated empirically)


def mov_multiplier(margin: int, elo_diff: float) -> float:
    """
    Margin of Victory multiplier — penalizes beating worse teams by a lot.
    Based on FiveThirtyEight's formula.
    """
    abs_margin = abs(margin)
    # ln(|margin| + 1) * (2.2 / (winner_elo_diff * 0.001 + 2.2))
    return np.log(abs_margin + 1) * (2.2 / (abs(elo_diff) * 0.001 + 2.2))


def update_elo(
    home_elo: float,
    away_elo: float,
    home_score: int,
    away_score: int,
    k: float = K_FACTOR,
    use_mov: bool = True,
) -> Tuple[float, float]:
    """
    Update ELO ratings after a game.
    Returns (new_home_elo, new_away_elo).
    """
    margin = home_score - away_score
    home_won = int(margin > 0)

    # Expected outcome
    home_exp = elo_win_probability(home_elo + HOME_COURT_ADVANTAGE, away_elo)
    away_exp = 1 - home_exp

    # MOV multiplier
    elo_diff = home_elo - away_elo
    multiplier = mov_multiplier(margin, elo_diff) if use_mov else 1.0

    # Update
    new_home = home_elo + k * multiplier * (home_won - home_exp)
    new_away = away_elo + k * multiplier * ((1 - home_won) - away_exp)

    return new_home, new_away


# =============================================================================
# SPLIT ELO (OFFENSIVE + DEFENSIVE)
# =============================================================================

def update_split_elo(
    home_off: float, home_def: float,
    away_off: float, away_def: float,
    home_pts: int, away_pts: int,
    k: float = K_FACTOR * 0.7,
) -> Tuple[float, float, float, float]:
    """
    Update offensive and defensive ELO separately.
    Home offensive ELO vs Away defensive ELO → expected home points.
    """
    # Offensive ELO update: home offense vs away defense
    home_off_new, away_def_new = update_elo(
        home_off, away_def,
        home_pts, away_pts,
        k=k, use_mov=False,
    )

    # Away offense vs home defense → expected away points
    away_off_new, home_def_new = update_elo(
        away_off, home_def,
        away_pts, home_pts,
        k=k, use_mov=False,
    )

    return home_off_new, home_def_new, away_off_new, away_def_new


# =============================================================================
# ELO SYSTEM CLASS
# =============================================================================

class ELOSystem:
    """
    Full ELO rating system manager.
    Processes all historical games chronologically and updates ratings.
    """

    def __init__(self, session: Session):
        self.session = session
        self.ratings: Dict[str, float] = {}     # team_id -> current ELO
        self.ratings_off: Dict[str, float] = {} # team_id -> offensive ELO
        self.ratings_def: Dict[str, float] = {} # team_id -> defensive ELO
        self.current_season: Optional[str] = None

    def _get_or_init_rating(self, team_id: str) -> float:
        """Get current rating or initialize to default."""
        return self.ratings.get(team_id, INITIAL_ELO)

    def _regress_season(self) -> None:
        """Regress all ratings toward mean at season start."""
        for team_id in list(self.ratings.keys()):
            self.ratings[team_id] = (
                SEASON_REGRESS * self.ratings[team_id] + (1 - SEASON_REGRESS) * INITIAL_ELO
            )
            self.ratings_off[team_id] = (
                SEASON_REGRESS * self.ratings_off.get(team_id, INITIAL_ELO) +
                (1 - SEASON_REGRESS) * INITIAL_ELO
            )
            self.ratings_def[team_id] = (
                SEASON_REGRESS * self.ratings_def.get(team_id, INITIAL_ELO) +
                (1 - SEASON_REGRESS) * INITIAL_ELO
            )

    def process_all_games(self, save_snapshots: bool = True) -> None:
        """Process all historical games chronologically."""
        logger.info("Building ELO ratings from all historical games...")

        games = (
            self.session.query(Game)
            .filter(Game.status == "final", Game.home_score.isnot(None))
            .order_by(Game.game_date)
            .all()
        )

        logger.info(f"Processing {len(games)} games for ELO...")

        for i, game in enumerate(games):
            # Season transition
            if game.season != self.current_season:
                if self.current_season is not None:
                    self._regress_season()
                self.current_season = game.season
                logger.info(f"  New season: {game.season}")

            home_id = game.home_team_id
            away_id = game.away_team_id

            # Get current ratings
            home_elo = self._get_or_init_rating(home_id)
            away_elo = self._get_or_init_rating(away_id)
            home_off = self.ratings_off.get(home_id, INITIAL_ELO)
            home_def = self.ratings_def.get(home_id, INITIAL_ELO)
            away_off = self.ratings_off.get(away_id, INITIAL_ELO)
            away_def = self.ratings_def.get(away_id, INITIAL_ELO)

            # Save pre-game snapshot
            if save_snapshots:
                self._save_snapshot(home_id, game.game_date, game.season, home_elo, home_off, home_def)
                self._save_snapshot(away_id, game.game_date, game.season, away_elo, away_off, away_def)

            # Update ratings
            k = K_FACTOR_PLAYOFF if game.is_playoff else K_FACTOR
            new_home, new_away = update_elo(
                home_elo, away_elo,
                game.home_score, game.away_score,
                k=k,
            )

            new_home_off, new_home_def, new_away_off, new_away_def = update_split_elo(
                home_off, home_def, away_off, away_def,
                game.home_score, game.away_score,
            )

            # Store new ratings
            self.ratings[home_id] = new_home
            self.ratings[away_id] = new_away
            self.ratings_off[home_id] = new_home_off
            self.ratings_def[home_id] = new_home_def
            self.ratings_off[away_id] = new_away_off
            self.ratings_def[away_id] = new_away_def

            if i % 1000 == 0:
                self.session.commit()

        self.session.commit()
        logger.info("✅ ELO ratings computed and saved.")

    def _save_snapshot(
        self, team_id: str, as_of: date, season: str,
        elo: float, elo_off: float, elo_def: float
    ) -> None:
        """Save a pre-game ELO snapshot."""
        existing = (
            self.session.query(ELORating)
            .filter_by(team_id=team_id, as_of_date=as_of)
            .first()
        )
        if existing:
            existing.elo = elo
            existing.elo_off = elo_off
            existing.elo_def = elo_def
        else:
            snapshot = ELORating(
                team_id=team_id,
                as_of_date=as_of,
                season=season,
                elo=elo,
                elo_off=elo_off,
                elo_def=elo_def,
                elo_adj=elo,
            )
            self.session.add(snapshot)

    def get_current_ratings(self) -> pd.DataFrame:
        """Return current ratings as a DataFrame."""
        records = []
        for team_id, elo in self.ratings.items():
            records.append({
                "team_id": team_id,
                "elo": elo,
                "elo_off": self.ratings_off.get(team_id, INITIAL_ELO),
                "elo_def": self.ratings_def.get(team_id, INITIAL_ELO),
                "rank": None,
            })

        df = pd.DataFrame(records)
        if not df.empty:
            df["rank"] = df["elo"].rank(ascending=False).astype(int)
            df = df.sort_values("elo", ascending=False)
        return df

    def predict_game(self, home_id: str, away_id: str) -> Dict:
        """Generate ELO-based prediction for a game."""
        home_elo = self._get_or_init_rating(home_id)
        away_elo = self._get_or_init_rating(away_id)

        predicted_margin = elo_predicted_margin(home_elo, away_elo)
        home_win_prob = elo_win_probability(home_elo + HOME_COURT_ADVANTAGE, away_elo)

        return {
            "home_id": home_id,
            "away_id": away_id,
            "home_elo": home_elo,
            "away_elo": away_elo,
            "elo_diff": home_elo - away_elo,
            "predicted_margin": predicted_margin,
            "home_win_prob": home_win_prob,
            "away_win_prob": 1 - home_win_prob,
        }


# =============================================================================
# SCHEDULE-ADJUSTED ELO
# =============================================================================

def compute_strength_of_schedule(
    team_id: str, before_date: date, session: Session, n: int = 20
) -> float:
    """
    Compute average opponent ELO for last N games.
    Higher = tougher schedule.
    """
    recent_games = (
        session.query(Game)
        .filter(
            (Game.home_team_id == team_id) | (Game.away_team_id == team_id),
            Game.game_date < before_date,
            Game.status == "final",
        )
        .order_by(Game.game_date.desc())
        .limit(n)
        .all()
    )

    if not recent_games:
        return INITIAL_ELO

    opp_elos = []
    for game in recent_games:
        opp_id = game.away_team_id if game.home_team_id == team_id else game.home_team_id
        opp_rating = (
            session.query(ELORating)
            .filter(
                ELORating.team_id == opp_id,
                ELORating.as_of_date <= game.game_date,
            )
            .order_by(ELORating.as_of_date.desc())
            .first()
        )
        if opp_rating:
            opp_elos.append(opp_rating.elo)

    return float(np.mean(opp_elos)) if opp_elos else INITIAL_ELO


if __name__ == "__main__":
    session = get_session()
    elo_system = ELOSystem(session)
    elo_system.process_all_games(save_snapshots=True)
    ratings = elo_system.get_current_ratings()
    print(ratings.to_string())
    session.close()
