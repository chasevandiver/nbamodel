"""
Database connection and schema management.
PostgreSQL via SQLAlchemy.
"""

import os
from sqlalchemy import create_engine, Column, Integer, Float, String, Date, Boolean, DateTime, ForeignKey, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.dialects.postgresql import JSONB
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

Base = declarative_base()
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///nba_model.db"))
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Game(Base):
    __tablename__ = "games"

    id = Column(Integer, primary_key=True)
    game_id = Column(String(20), unique=True, nullable=False)
    season = Column(Integer, nullable=False)
    game_date = Column(Date, nullable=False)
    home_team = Column(String(3), nullable=False)
    away_team = Column(String(3), nullable=False)
    home_score = Column(Integer)
    away_score = Column(Integer)
    home_margin = Column(Integer)       # home_score - away_score
    is_completed = Column(Boolean, default=False)
    playoff = Column(Boolean, default=False)

    __table_args__ = (
        Index("idx_games_date", "game_date"),
        Index("idx_games_season", "season"),
        Index("idx_games_teams", "home_team", "away_team"),
    )


class TeamGameStats(Base):
    __tablename__ = "team_game_stats"

    id = Column(Integer, primary_key=True)
    game_id = Column(String(20), ForeignKey("games.game_id"), nullable=False)
    team = Column(String(3), nullable=False)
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


class Odds(Base):
    __tablename__ = "odds"

    id = Column(Integer, primary_key=True)
    game_id = Column(String(20), ForeignKey("games.game_id"), nullable=False)
    book = Column(String(50))
    captured_at = Column(DateTime, default=datetime.utcnow)

    open_spread = Column(Float)
    close_spread = Column(Float)
    home_ml = Column(Integer)
    away_ml = Column(Integer)
    open_total = Column(Float)
    close_total = Column(Float)

    # Market signals
    home_spread_pct = Column(Float)    # % of bets on home spread
    home_money_pct = Column(Float)     # % of money on home spread
    line_movement = Column(Float)      # close - open spread

    __table_args__ = (Index("idx_odds_game", "game_id"),)


class PlayerGame(Base):
    __tablename__ = "player_games"

    id = Column(Integer, primary_key=True)
    game_id = Column(String(20), ForeignKey("games.game_id"), nullable=False)
    player_id = Column(String(20), nullable=False)
    player_name = Column(String(100))
    team = Column(String(3))
    is_home = Column(Boolean)

    minutes = Column(Float)
    pts = Column(Float)
    reb = Column(Float)
    ast = Column(Float)
    plus_minus = Column(Float)
    usg_pct = Column(Float)
    bpm = Column(Float)
    raptor = Column(Float)

    __table_args__ = (
        Index("idx_pg_game", "game_id"),
        Index("idx_pg_player", "player_id"),
    )


class InjuryReport(Base):
    __tablename__ = "injury_reports"

    id = Column(Integer, primary_key=True)
    report_date = Column(Date, nullable=False)
    player_id = Column(String(20))
    player_name = Column(String(100))
    team = Column(String(3))
    status = Column(String(20))        # Out, Doubtful, Questionable, Available
    injury_type = Column(String(100))
    estimated_impact = Column(Float)   # Estimated pts impact on team offense/defense

    __table_args__ = (Index("idx_inj_date_team", "report_date", "team"),)


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True)
    game_id = Column(String(20), ForeignKey("games.game_id"), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    model_version = Column(String(20))

    # Model outputs
    predicted_margin = Column(Float)          # Positive = home team wins by X
    home_cover_prob = Column(Float)           # P(home covers spread)
    model_spread = Column(Float)              # Effective spread from model
    vegas_spread = Column(Float)
    edge = Column(Float)                      # model_spread - vegas_spread
    confidence = Column(Float)                # Calibrated confidence [0,1]

    # Component model scores
    gbm_margin = Column(Float)
    lstm_margin = Column(Float)
    elo_margin = Column(Float)

    # Bet recommendation
    recommended_bet = Column(String(20))      # HOME_COVER, AWAY_COVER, NO_BET
    kelly_fraction = Column(Float)            # Suggested bet size as % of bankroll
    suggested_units = Column(Float)

    # Outcome (filled after game)
    actual_margin = Column(Float)
    covered = Column(Boolean)                 # Did recommended side cover?
    clv = Column(Float)                       # Closing line value

    __table_args__ = (Index("idx_pred_game", "game_id"),)


class EloRating(Base):
    __tablename__ = "elo_ratings"

    id = Column(Integer, primary_key=True)
    team = Column(String(3), nullable=False)
    date = Column(Date, nullable=False)
    elo = Column(Float, nullable=False)
    offense_elo = Column(Float)
    defense_elo = Column(Float)

    __table_args__ = (
        Index("idx_elo_team_date", "team", "date"),
    )


def init_db():
    Base.metadata.create_all(bind=engine)
    print("Database initialized.")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
