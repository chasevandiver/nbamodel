"""
Database connection and schema management.
PostgreSQL via SQLAlchemy.
"""

import os
from sqlalchemy import create_engine, Column, Integer, Float, String, Date, Boolean, DateTime, ForeignKey, Index, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.dialects.postgresql import JSONB
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

Base = declarative_base()
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///nba_model.db"))
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


# =============================================================================
# TEAMS & PLAYERS
# =============================================================================

class Team(Base):
    __tablename__ = "teams"

    team_id = Column(String(3), primary_key=True)
    full_name = Column(String(100), nullable=False)
    city = Column(String(50))
    conference = Column(String(10))
    division = Column(String(20))
    altitude_ft = Column(Integer, default=0)


class Player(Base):
    __tablename__ = "players"

    player_id = Column(String(20), primary_key=True)
    full_name = Column(String(100), nullable=False)
    team_id = Column(String(3), ForeignKey("teams.team_id"))
    position = Column(String(5))
    is_active = Column(Boolean, default=True)


# =============================================================================
# GAMES
# =============================================================================

class Game(Base):
    __tablename__ = "games"

    id = Column(Integer, primary_key=True)
    game_id = Column(String(20), unique=True, nullable=False)
    season = Column(Integer, nullable=False)
    game_date = Column(Date, nullable=False)

    # Support both column naming conventions
    home_team = Column(String(3))
    away_team = Column(String(3))
    home_team_id = Column(String(3))
    away_team_id = Column(String(3))

    home_score = Column(Integer)
    away_score = Column(Integer)
    home_margin = Column(Integer)
    is_completed = Column(Boolean, default=False)
    status = Column(String(20), default="scheduled")
    playoff = Column(Boolean, default=False)

    # Rest days
    home_rest_days = Column(Integer)
    away_rest_days = Column(Integer)
    home_b2b = Column(Boolean, default=False)
    away_b2b = Column(Boolean, default=False)

    __table_args__ = (
        Index("idx_games_date", "game_date"),
        Index("idx_games_season", "season"),
        Index("idx_games_teams", "home_team", "away_team"),
    )


# =============================================================================
# TEAM GAME STATS (box scores)
# =============================================================================

class TeamGameStats(Base):
    __tablename__ = "team_game_stats"

    id = Column(Integer, primary_key=True)
    game_id = Column(String(20), ForeignKey("games.game_id"), nullable=False)
    team = Column(String(3), nullable=False)
    team_id = Column(String(3))
    is_home = Column(Boolean, nullable=False)

    # Box score
    pts = Column(Float)
    fg_pct = Column(Float)
    fg3_pct = Column(Float)
    ft_pct = Column(Float)
    reb = Column(Float)
    ast = Column(Float)
    stl = Column(Float)
    blk = Column(Float)
    tov = Column(Float)
    pf = Column(Float)
    pace = Column(Float)

    # Advanced
    off_rtg = Column(Float)
    def_rtg = Column(Float)
    net_rtg = Column(Float)
    efg_pct = Column(Float)
    ts_pct = Column(Float)
    tov_pct = Column(Float)
    oreb_pct = Column(Float)
    ft_rate = Column(Float)
    fg3a_rate = Column(Float)

    __table_args__ = (
        Index("idx_tgs_game", "game_id"),
        Index("idx_tgs_team", "team"),
    )


# =============================================================================
# PLAYER GAME STATS
# =============================================================================

class PlayerGameStats(Base):
    __tablename__ = "player_game_stats"

    id = Column(Integer, primary_key=True)
    game_id = Column(String(20), ForeignKey("games.game_id"), nullable=False)
    player_id = Column(String(20), nullable=False)
    player_name = Column(String(100))
    team = Column(String(3))
    team_id = Column(String(3))
    is_home = Column(Boolean)

    minutes = Column(Float)
    pts = Column(Float)
    reb = Column(Float)
    ast = Column(Float)
    stl = Column(Float)
    blk = Column(Float)
    tov = Column(Float)
    plus_minus = Column(Float)
    usg_pct = Column(Float)
    bpm = Column(Float)

    __table_args__ = (
        Index("idx_pgs_game", "game_id"),
        Index("idx_pgs_player", "player_id"),
    )


# Keep old name as alias for compatibility
PlayerGame = PlayerGameStats


# =============================================================================
# BETTING LINES
# =============================================================================

class BettingLine(Base):
    __tablename__ = "betting_lines"

    id = Column(Integer, primary_key=True)
    game_id = Column(String(20), ForeignKey("games.game_id"), nullable=False)
    sportsbook = Column(String(50))
    book = Column(String(50))
    captured_at = Column(DateTime, default=datetime.utcnow)

    spread_open = Column(Float)
    spread_current = Column(Float)
    open_spread = Column(Float)
    close_spread = Column(Float)
    total_open = Column(Float)
    total_current = Column(Float)
    open_total = Column(Float)
    close_total = Column(Float)

    home_ml = Column(Integer)
    away_ml = Column(Integer)

    # Public betting %
    spread_public_pct_home = Column(Float)
    home_spread_pct = Column(Float)
    home_money_pct = Column(Float)
    sharp_pct_home = Column(Float)

    line_movement = Column(Float)
    reverse_line_movement = Column(Boolean, default=False)
    steam_move = Column(Boolean, default=False)
    last_updated = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (Index("idx_bl_game", "game_id"),)


# Keep Odds as alias for compatibility
Odds = BettingLine


# =============================================================================
# ELO RATINGS
# =============================================================================

class ELORating(Base):
    __tablename__ = "elo_ratings"

    id = Column(Integer, primary_key=True)
    team_id = Column(String(3), nullable=False)
    team = Column(String(3))
    as_of_date = Column(Date, nullable=False)
    date = Column(Date)
    elo = Column(Float, nullable=False)
    elo_off = Column(Float)
    elo_def = Column(Float)
    offense_elo = Column(Float)
    defense_elo = Column(Float)

    __table_args__ = (
        Index("idx_elo_team_date", "team_id", "as_of_date"),
    )


# Keep old name as alias
EloRating = ELORating


# =============================================================================
# INJURY REPORTS
# =============================================================================

class InjuryReport(Base):
    __tablename__ = "injury_reports"

    id = Column(Integer, primary_key=True)
    report_date = Column(Date, nullable=False)
    player_id = Column(String(20))
    player_name = Column(String(100))
    team = Column(String(3))
    team_id = Column(String(3))
    status = Column(String(20))
    injury_type = Column(String(100))
    estimated_impact = Column(Float)

    __table_args__ = (Index("idx_inj_date_team", "report_date", "team"),)


# =============================================================================
# TEAM ROLLING METRICS
# =============================================================================

class TeamRollingMetrics(Base):
    __tablename__ = "team_rolling_metrics"

    id = Column(Integer, primary_key=True)
    team_id = Column(String(3), nullable=False)
    as_of_date = Column(Date, nullable=False)
    window = Column(Integer)  # 5, 10, 20 games

    off_rtg = Column(Float)
    def_rtg = Column(Float)
    net_rtg = Column(Float)
    pace = Column(Float)
    efg_pct = Column(Float)
    ts_pct = Column(Float)
    avg_margin = Column(Float)
    win_pct = Column(Float)

    __table_args__ = (
        Index("idx_trm_team_date", "team_id", "as_of_date"),
    )


# =============================================================================
# PREDICTIONS
# =============================================================================

class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True)
    game_id = Column(String(20), ForeignKey("games.game_id"), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    model_version = Column(String(20))

    predicted_margin = Column(Float)
    home_cover_prob = Column(Float)
    away_cover_prob = Column(Float)
    model_spread = Column(Float)
    vegas_spread = Column(Float)
    edge = Column(Float)
    edge_pct = Column(Float)
    confidence = Column(Float)
    confidence_score = Column(Float)

    # Component scores
    gbm_margin = Column(Float)
    lgbm_margin = Column(Float)
    lstm_margin = Column(Float)
    elo_margin = Column(Float)

    # Bet recommendation
    recommended_bet = Column(String(20))
    is_recommended_bet = Column(Boolean, default=False)
    recommended_side = Column(String(20))
    kelly_fraction = Column(Float)
    suggested_units = Column(Float)

    # Outcome
    actual_margin = Column(Float)
    covered = Column(Boolean)
    bet_won = Column(Boolean)
    clv = Column(Float)

    __table_args__ = (Index("idx_pred_game", "game_id"),)


# =============================================================================
# MODEL PERFORMANCE
# =============================================================================

class ModelPerformance(Base):
    __tablename__ = "model_performance"

    id = Column(Integer, primary_key=True)
    season = Column(String(10))
    as_of_date = Column(Date)
    total_bets = Column(Integer)
    wins = Column(Integer)
    losses = Column(Integer)
    ats_win_rate = Column(Float)
    roi = Column(Float)
    avg_edge = Column(Float)
    avg_clv = Column(Float)


# =============================================================================
# DB FUNCTIONS
# =============================================================================

def init_db():
    Base.metadata.create_all(bind=engine)
    print("Database initialized.")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_session():
    return SessionLocal()
