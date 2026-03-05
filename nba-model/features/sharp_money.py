"""
Sharp Money Detection Module
=============================
The difference between a line moving from -4 to -5.5 because of public money
vs. sharp money is enormous. Sharp action is predictive. Public action is noise.

How sharp money detection works:
1. Track line movement direction (which way did the line move?)
2. Track betting % vs. money % splits (if 70% of bets on Team A but line moves to Team B → sharp money on B)
3. Reverse line movement (RLM): Line moves AGAINST the public — strong sharp signal
4. Steam moves: Multiple books move within seconds — coordinated sharp syndicate action
5. Closing line value (CLV): Did we beat the close? Long-term CLV > 0 = real edge

Key insight: Sharp money leaves fingerprints in the line. When 72% of bets are
on the favorite but the line drops from -7 to -5.5, sharps hammered the dog.
That's a FADE THE PUBLIC + FOLLOW THE SHARP signal.

Data sources:
- The Odds API (free tier): Multiple book spreads
- Action Network API: Bet % and money %  
- Pinnacle: Sharpest book in the world — their line movement is the gold standard
"""

import os
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from typing import Optional
from loguru import logger


# ── CONSTANTS ─────────────────────────────────────────────────────────────────

# Books sorted by sharpness (Pinnacle = sharpest, bet365 next, etc.)
SHARP_BOOKS = ["pinnacle", "betfair", "bet365", "draftkings", "fanduel"]
SQUARE_BOOKS = ["bovada", "mybookie", "betonline"]

# Steam move threshold: X books moving within Y minutes
STEAM_BOOK_COUNT = 4
STEAM_TIME_WINDOW_MINUTES = 8

# Reverse line movement: line moves by X pts against public % direction
RLM_THRESHOLD = 0.5  # Points the line needs to move against the crowd

# Sharp money threshold: money % significantly differs from bet %
SHARP_MONEY_SPLIT_THRESHOLD = 15  # % difference between bet% and money%


# ── LINE SNAPSHOT ─────────────────────────────────────────────────────────────

class LineSnapshot:
    """A point-in-time snapshot of a line across multiple books."""

    def __init__(self, game_id: str, home_team: str, away_team: str,
                 timestamp: datetime, book_lines: dict[str, float]):
        self.game_id = game_id
        self.home_team = home_team
        self.away_team = away_team
        self.timestamp = timestamp
        self.book_lines = book_lines  # {book_name: home_spread}

    def consensus_line(self) -> float:
        """Average line across all available books."""
        lines = list(self.book_lines.values())
        return float(np.mean(lines)) if lines else 0.0

    def pinnacle_line(self) -> Optional[float]:
        """Pinnacle line — most accurate market price."""
        return self.book_lines.get("pinnacle")

    def sharp_consensus(self) -> Optional[float]:
        """Average of sharp book lines only."""
        sharp_lines = [v for k, v in self.book_lines.items() if k in SHARP_BOOKS]
        return float(np.mean(sharp_lines)) if sharp_lines else None

    def square_consensus(self) -> Optional[float]:
        """Average of square book lines."""
        sq_lines = [v for k, v in self.book_lines.items() if k in SQUARE_BOOKS]
        return float(np.mean(sq_lines)) if sq_lines else None

    def sharp_vs_square_diff(self) -> Optional[float]:
        """Sharp book consensus minus square book consensus."""
        sharp = self.sharp_consensus()
        square = self.square_consensus()
        if sharp is not None and square is not None:
            return sharp - square
        return None


# ── LINE HISTORY TRACKER ──────────────────────────────────────────────────────

class LineHistoryTracker:
    """
    Tracks line history for a game from open to close.
    Detects steam moves, reverse line movement, and sharp action.
    """

    def __init__(self, game_id: str, home_team: str, away_team: str):
        self.game_id = game_id
        self.home_team = home_team
        self.away_team = away_team
        self.snapshots: list[LineSnapshot] = []

    def add_snapshot(self, snapshot: LineSnapshot):
        self.snapshots.append(snapshot)
        self.snapshots.sort(key=lambda s: s.timestamp)

    @property
    def opening_line(self) -> Optional[float]:
        return self.snapshots[0].consensus_line() if self.snapshots else None

    @property
    def current_line(self) -> Optional[float]:
        return self.snapshots[-1].consensus_line() if self.snapshots else None

    @property
    def closing_line(self) -> Optional[float]:
        """Same as current — will be 'closing' once game tips."""
        return self.current_line

    def total_movement(self) -> Optional[float]:
        """Total line movement from open to current (positive = moved toward home)."""
        if len(self.snapshots) < 2:
            return None
        return self.current_line - self.opening_line

    def detect_steam_move(self) -> Optional[dict]:
        """
        Steam move: Multiple sharp books move simultaneously.
        This signals coordinated syndicate action.
        """
        if len(self.snapshots) < 2:
            return None

        for i in range(1, len(self.snapshots)):
            prev = self.snapshots[i - 1]
            curr = self.snapshots[i]
            time_diff = (curr.timestamp - prev.timestamp).total_seconds() / 60

            if time_diff > STEAM_TIME_WINDOW_MINUTES:
                continue

            # Count how many sharp books moved
            moved_books = []
            for book in SHARP_BOOKS:
                prev_line = prev.book_lines.get(book)
                curr_line = curr.book_lines.get(book)
                if prev_line is not None and curr_line is not None:
                    if abs(curr_line - prev_line) >= 0.5:
                        moved_books.append(book)

            if len(moved_books) >= STEAM_BOOK_COUNT:
                return {
                    "detected": True,
                    "timestamp": curr.timestamp.isoformat(),
                    "books_moved": moved_books,
                    "move_size": curr.consensus_line() - prev.consensus_line(),
                    "direction": "home" if curr.consensus_line() < prev.consensus_line() else "away",
                }

        return {"detected": False}

    def detect_reverse_line_movement(self, bet_pct_home: float) -> Optional[dict]:
        """
        Reverse Line Movement: Line moves AGAINST the public betting %.
        
        Classic RLM example:
        - 72% of bets on the favorite (home -7)
        - Line moves from -7 to -5.5
        - Despite public backing the favorite, line dropped = sharp money on underdog
        
        This is one of the most reliable sharp money signals.
        """
        movement = self.total_movement()
        if movement is None:
            return None

        # Public is on home (>55% bets on home)
        public_on_home = bet_pct_home > 55
        # Line moved against home (line got smaller)
        line_moved_against_home = movement > RLM_THRESHOLD

        # Public on home, line moved away from home = RLM (sharps on away)
        if public_on_home and line_moved_against_home:
            return {
                "detected": True,
                "direction": "sharp_on_away",
                "bet_pct_home": bet_pct_home,
                "line_movement": movement,
                "signal_strength": min(abs(movement) / 2.0, 1.0),
            }

        # Public on away, line moved toward home = RLM (sharps on home)
        if not public_on_home and movement < -RLM_THRESHOLD:
            return {
                "detected": True,
                "direction": "sharp_on_home",
                "bet_pct_home": bet_pct_home,
                "line_movement": movement,
                "signal_strength": min(abs(movement) / 2.0, 1.0),
            }

        return {"detected": False}


# ── MARKET DATA FETCHER ───────────────────────────────────────────────────────

def fetch_multi_book_lines(sport: str = "basketball_nba") -> list[dict]:
    """Fetch lines from The Odds API across all available books."""
    api_key = os.getenv("ODDS_API_KEY", "")
    if not api_key:
        logger.warning("No ODDS_API_KEY — returning empty lines")
        return []

    url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds/"
    params = {
        "apiKey": api_key,
        "regions": "us,us2,uk,eu",
        "markets": "spreads",
        "oddsFormat": "american",
        "bookmakers": ",".join(SHARP_BOOKS + SQUARE_BOOKS),
    }
    try:
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error(f"Multi-book odds fetch failed: {e}")
        return []


def fetch_action_network_splits(game_id: str) -> Optional[dict]:
    """
    Fetch bet% and money% splits from Action Network.
    This shows PUBLIC vs SHARP divergence.
    
    Note: Requires Action Network Pro subscription for real data.
    This is the structure you'd get back.
    """
    # Action Network has an unofficial API — structure shown here
    # In production, use their official partner API or scrape their public data
    url = f"https://api.actionnetwork.com/web/v1/games/{game_id}"
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            game = data.get("game", {})
            return {
                "home_bet_pct": game.get("spread_home_bet_pct"),
                "away_bet_pct": game.get("spread_away_bet_pct"),
                "home_money_pct": game.get("spread_home_money_pct"),
                "away_money_pct": game.get("spread_away_money_pct"),
            }
    except Exception as e:
        logger.debug(f"Action Network fetch failed for {game_id}: {e}")

    return None


# ── SHARP MONEY FEATURES ──────────────────────────────────────────────────────

def build_sharp_money_features(
    game_id: str,
    home_team: str,
    away_team: str,
    odds_data: list[dict],
    bet_splits: Optional[dict] = None,
    line_history: Optional[LineHistoryTracker] = None,
) -> dict:
    """
    Build all sharp money features for a game.
    """
    features = {
        "sharp_steam_detected": 0,
        "sharp_steam_direction": 0,       # +1 = sharp on home, -1 = sharp on away
        "rlm_detected": 0,
        "rlm_direction": 0,               # +1 = sharp on home, -1 = sharp on away
        "rlm_signal_strength": 0.0,
        "line_movement_total": 0.0,
        "line_movement_direction": 0,     # +1 = moved toward home, -1 = away
        "sharp_vs_square_diff": 0.0,      # Sharp books vs square books spread gap
        "public_pct_home": 50.0,          # Default 50/50
        "money_pct_home": 50.0,
        "sharp_money_divergence": 0.0,    # money% - bet% (positive = sharp on home)
        "books_available": 0,
        "line_variance": 0.0,             # Disagreement across books
        "pinnacle_line": None,
        "consensus_line": 0.0,
    }

    # Parse current odds data
    for game in odds_data:
        if (home_team.lower() in game.get("home_team", "").lower() or
                away_team.lower() in game.get("away_team", "").lower()):

            # Build book line dict
            book_lines = {}
            for bm in game.get("bookmakers", []):
                book_name = bm.get("key", "")
                for market in bm.get("markets", []):
                    if market["type"] == "spreads":
                        for outcome in market["outcomes"]:
                            if home_team.lower() in outcome.get("name", "").lower():
                                book_lines[book_name] = float(outcome.get("point", 0))

            if book_lines:
                lines = list(book_lines.values())
                features["books_available"] = len(lines)
                features["consensus_line"] = round(float(np.mean(lines)), 2)
                features["line_variance"] = round(float(np.var(lines)), 4)

                # Sharp vs square
                sharp = [v for k, v in book_lines.items() if k in SHARP_BOOKS]
                square = [v for k, v in book_lines.items() if k in SQUARE_BOOKS]
                if sharp and square:
                    features["sharp_vs_square_diff"] = round(np.mean(sharp) - np.mean(square), 3)
                if "pinnacle" in book_lines:
                    features["pinnacle_line"] = book_lines["pinnacle"]

            break

    # Apply line history signals
    if line_history:
        movement = line_history.total_movement()
        if movement is not None:
            features["line_movement_total"] = round(movement, 2)
            features["line_movement_direction"] = 1 if movement < 0 else -1

        steam = line_history.detect_steam_move()
        if steam and steam.get("detected"):
            features["sharp_steam_detected"] = 1
            features["sharp_steam_direction"] = 1 if steam["direction"] == "home" else -1

    # Apply bet split signals
    if bet_splits:
        home_bet_pct = bet_splits.get("home_bet_pct") or 50.0
        home_money_pct = bet_splits.get("home_money_pct") or 50.0
        features["public_pct_home"] = home_bet_pct
        features["money_pct_home"] = home_money_pct
        features["sharp_money_divergence"] = round(home_money_pct - home_bet_pct, 2)

        # Detect RLM if we have line history
        if line_history:
            rlm = line_history.detect_reverse_line_movement(home_bet_pct)
            if rlm and rlm.get("detected"):
                features["rlm_detected"] = 1
                features["rlm_direction"] = 1 if rlm["direction"] == "sharp_on_home" else -1
                features["rlm_signal_strength"] = round(rlm["signal_strength"], 3)

    # Composite sharp signal score (-1 to +1, positive = sharp on home)
    sharp_signals = []
    if features["sharp_steam_detected"]:
        sharp_signals.append(features["sharp_steam_direction"] * 0.8)
    if features["rlm_detected"]:
        sharp_signals.append(features["rlm_direction"] * features["rlm_signal_strength"])
    if abs(features["sharp_vs_square_diff"]) > 0.3:
        sharp_signals.append(np.sign(features["sharp_vs_square_diff"]) * 0.4)
    if abs(features["sharp_money_divergence"]) > SHARP_MONEY_SPLIT_THRESHOLD:
        sharp_signals.append(np.sign(features["sharp_money_divergence"]) * 0.5)

    features["composite_sharp_signal"] = round(float(np.mean(sharp_signals)) if sharp_signals else 0.0, 3)
    features["sharp_signal_count"] = len(sharp_signals)

    return features
