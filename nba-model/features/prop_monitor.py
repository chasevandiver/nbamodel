"""
Player Prop Monitor
====================
Player prop lines move faster than injury reports.

When a star player's points prop drops from 28.5 to 22.5 the morning of
a game, that's a stronger injury signal than waiting for the official report
at 5:30pm ET. Sportsbooks have better intel than beat reporters.

This module:
1. Tracks player prop lines (pts, reb, ast) across books
2. Detects significant prop line drops that suggest injury/limited minutes
3. Converts prop signals to team-level spread impact estimates
4. Catches "load management" decisions before official announcement

The prop line is a MARKET SIGNAL. Books don't want to be wrong. If they're
cutting a player's points prop, they know something.
"""

import os
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from typing import Optional
from loguru import logger


# ── THRESHOLDS ────────────────────────────────────────────────────────────────

# A prop drop this large signals possible absence/limited role
PROP_DROP_SIGNIFICANT = 4.0       # Points drop that triggers alert
PROP_DROP_CRITICAL = 8.0          # Likely scratch or DNP
PROP_DROP_MINUTES_PROXY = 3.0     # Assists/rebounds drop signaling reduced minutes

# BPM tiers for impact estimation
STAR_BPM_THRESHOLD = 4.0          # All-Star caliber
STARTER_BPM_THRESHOLD = 1.5       # Clear starter


# ── DATA STRUCTURES ───────────────────────────────────────────────────────────

class PropSnapshot:
    """Point-in-time prop line for a player."""

    def __init__(self, player_name: str, team: str, game_date: str,
                 prop_type: str, line: float, timestamp: datetime,
                 book: str = "consensus"):
        self.player_name = player_name
        self.team = team
        self.game_date = game_date
        self.prop_type = prop_type    # "points", "rebounds", "assists", "minutes"
        self.line = line
        self.timestamp = timestamp
        self.book = book


class PropAlert:
    """Alert triggered when a prop line moves significantly."""

    def __init__(self, player_name: str, team: str,
                 prop_type: str, opening_line: float, current_line: float,
                 drop_size: float, signal_type: str):
        self.player_name = player_name
        self.team = team
        self.prop_type = prop_type
        self.opening_line = opening_line
        self.current_line = current_line
        self.drop_size = drop_size        # Absolute drop (negative = line went down)
        self.signal_type = signal_type    # "possible_scratch", "limited_minutes", "dnp_likely"
        self.detected_at = datetime.now()

    def to_dict(self) -> dict:
        return {
            "player": self.player_name,
            "team": self.team,
            "prop": self.prop_type,
            "opening": self.opening_line,
            "current": self.current_line,
            "drop": self.drop_size,
            "signal": self.signal_type,
            "detected_at": self.detected_at.isoformat(),
        }


# ── PROP LINE FETCHER ─────────────────────────────────────────────────────────

def fetch_player_props(sport: str = "basketball_nba",
                       prop_markets: str = "player_points,player_rebounds,player_assists") -> list[dict]:
    """
    Fetch player prop lines from The Odds API.
    Note: Player props require a paid tier on most odds APIs.
    """
    api_key = os.getenv("ODDS_API_KEY", "")
    if not api_key:
        logger.warning("No ODDS_API_KEY — skipping prop fetch")
        return []

    url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds/"
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": prop_markets,
        "oddsFormat": "american",
    }

    try:
        resp = requests.get(url, params=params, timeout=25)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error(f"Player props fetch failed: {e}")
        return []


def parse_props_to_snapshots(odds_data: list[dict]) -> list[PropSnapshot]:
    """Parse raw odds API response into PropSnapshot objects."""
    snapshots = []
    now = datetime.now()

    for game in odds_data:
        home_team = game.get("home_team", "")
        commence = game.get("commence_time", "")

        for bm in game.get("bookmakers", []):
            book = bm.get("key", "")
            for market in bm.get("markets", []):
                mtype = market.get("key", "")
                if not mtype.startswith("player_"):
                    continue

                prop_type = mtype.replace("player_", "")  # "points", "rebounds", etc.

                for outcome in market.get("outcomes", []):
                    if outcome.get("type") != "Over":
                        continue
                    player = outcome.get("description", "")
                    line = outcome.get("point", 0)
                    team = home_team  # Would need better matching in production

                    snapshots.append(PropSnapshot(
                        player_name=player,
                        team=team,
                        game_date=commence[:10] if commence else "",
                        prop_type=prop_type,
                        line=float(line),
                        timestamp=now,
                        book=book,
                    ))

    return snapshots


# ── PROP HISTORY TRACKER ──────────────────────────────────────────────────────

class PropHistoryTracker:
    """
    Tracks prop line history for all players for today's games.
    Detects significant moves that signal injury or limited role.
    """

    def __init__(self):
        self.history: dict[tuple, list[PropSnapshot]] = {}  # (player, prop_type) -> snapshots
        self.alerts: list[PropAlert] = []

    def add_snapshots(self, snapshots: list[PropSnapshot]):
        for snap in snapshots:
            key = (snap.player_name, snap.prop_type)
            if key not in self.history:
                self.history[key] = []
            self.history[key].append(snap)
            self.history[key].sort(key=lambda s: s.timestamp)

    def get_opening_line(self, player: str, prop_type: str) -> Optional[float]:
        key = (player, prop_type)
        snaps = self.history.get(key, [])
        return snaps[0].line if snaps else None

    def get_current_line(self, player: str, prop_type: str) -> Optional[float]:
        key = (player, prop_type)
        snaps = self.history.get(key, [])
        return snaps[-1].line if snaps else None

    def detect_alerts(self) -> list[PropAlert]:
        """Scan all tracked props and generate alerts for significant moves."""
        self.alerts = []

        for (player, prop_type), snaps in self.history.items():
            if len(snaps) < 2:
                continue

            opening = snaps[0].line
            current = snaps[-1].line
            drop = current - opening  # Negative = line dropped

            if prop_type == "points":
                if drop <= -PROP_DROP_CRITICAL:
                    signal = "dnp_likely"
                elif drop <= -PROP_DROP_SIGNIFICANT:
                    signal = "possible_scratch"
                else:
                    continue
            elif prop_type in ("rebounds", "assists"):
                if drop <= -PROP_DROP_MINUTES_PROXY:
                    signal = "limited_minutes"
                else:
                    continue
            elif prop_type == "minutes":
                if drop <= -5.0:
                    signal = "limited_minutes"
                else:
                    continue
            else:
                continue

            team = snaps[-1].team
            alert = PropAlert(
                player_name=player,
                team=team,
                prop_type=prop_type,
                opening_line=opening,
                current_line=current,
                drop_size=drop,
                signal_type=signal,
            )
            self.alerts.append(alert)
            logger.info(f"★ PROP ALERT: {player} ({team}) {prop_type} "
                       f"{opening:.1f} → {current:.1f} [{signal.upper()}]")

        return self.alerts


# ── IMPACT ESTIMATION ─────────────────────────────────────────────────────────

def estimate_prop_signal_impact(
    alerts: list[PropAlert],
    player_stats: pd.DataFrame,
) -> dict[str, dict]:
    """
    Convert prop alerts into team-level impact estimates.

    For each alerted player:
    1. Look up their BPM/VORP
    2. Estimate the spread impact of their absence/reduced role
    3. Aggregate by team

    Returns: {team_abbr: {"spread_impact": float, "alerts": [...]}}
    """
    if not alerts:
        return {}

    if not player_stats.empty and "PLAYER_NAME" in player_stats.columns:
        ps = player_stats.copy()
        ps["name_norm"] = ps["PLAYER_NAME"].str.lower().str.strip()
    else:
        ps = pd.DataFrame()

    team_impacts = {}

    for alert in alerts:
        team = alert.team
        if team not in team_impacts:
            team_impacts[team] = {"spread_impact": 0.0, "alerts": [], "stars_affected": 0}

        # Look up player BPM
        player_bpm = 0.0
        if not ps.empty:
            name_norm = alert.player_name.lower().strip()
            match = ps[ps["name_norm"] == name_norm]
            if match.empty:
                last = name_norm.split()[-1] if name_norm else ""
                match = ps[ps["name_norm"].str.contains(last, na=False)] if last else pd.DataFrame()
            if not match.empty:
                player_bpm = float(match.iloc[0].get("BPM", 0.0))

        # Estimate impact
        if alert.signal_type == "dnp_likely":
            # Full absence: starter replacement impact
            replacement_bpm = -2.0
            bpm_delta = replacement_bpm - player_bpm
            minutes_affected = 30
            impact_factor = 0.90  # 90% confidence this player is out

        elif alert.signal_type == "possible_scratch":
            bpm_delta = (-2.0 - player_bpm) * 0.6  # Partial absence
            minutes_affected = 20
            impact_factor = 0.65

        elif alert.signal_type == "limited_minutes":
            # Player plays, but reduced role
            prop_drop_fraction = abs(alert.drop_size) / max(alert.opening_line, 1)
            bpm_delta = player_bpm * -prop_drop_fraction * 0.5
            minutes_affected = 15
            impact_factor = 0.75

        else:
            continue

        # Spread impact (net rating points × possessions)
        net_impact = bpm_delta * (minutes_affected / 48) * (98 / 100)
        spread_impact = net_impact * impact_factor

        team_impacts[team]["spread_impact"] += spread_impact
        team_impacts[team]["alerts"].append(alert.to_dict())

        if player_bpm >= STAR_BPM_THRESHOLD:
            team_impacts[team]["stars_affected"] += 1

    return team_impacts


def get_prop_features(
    home_team: str,
    away_team: str,
    prop_tracker: PropHistoryTracker,
    player_stats: pd.DataFrame,
) -> dict:
    """
    Master function: compute all prop-based features for a game.
    """
    alerts = prop_tracker.detect_alerts()

    if not alerts:
        return {
            "prop_home_impact": 0.0,
            "prop_away_impact": 0.0,
            "prop_net_impact": 0.0,
            "prop_alerts_home": 0,
            "prop_alerts_away": 0,
            "prop_stars_affected_home": 0,
            "prop_stars_affected_away": 0,
            "prop_signal_detected": 0,
        }

    impacts = estimate_prop_signal_impact(alerts, player_stats)

    home_data = impacts.get(home_team, {"spread_impact": 0.0, "alerts": [], "stars_affected": 0})
    away_data = impacts.get(away_team, {"spread_impact": 0.0, "alerts": [], "stars_affected": 0})

    return {
        "prop_home_impact": round(home_data["spread_impact"], 3),
        "prop_away_impact": round(away_data["spread_impact"], 3),
        "prop_net_impact": round(home_data["spread_impact"] - away_data["spread_impact"], 3),
        "prop_alerts_home": len(home_data["alerts"]),
        "prop_alerts_away": len(away_data["alerts"]),
        "prop_stars_affected_home": home_data["stars_affected"],
        "prop_stars_affected_away": away_data["stars_affected"],
        "prop_signal_detected": 1 if (home_data["alerts"] or away_data["alerts"]) else 0,
    }
