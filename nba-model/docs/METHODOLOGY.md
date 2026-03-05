# NBA Betting Model — Methodology

## 1. Overview

This system predicts NBA game outcomes using a multi-model ensemble that combines gradient boosting, LSTM neural networks, and Bayesian ELO ratings. The final output is a predicted margin of victory and a calibrated probability of covering the spread.

## 2. Data Sources

| Source | Data | Update Frequency |
|--------|------|-----------------|
| NBA Stats API (`nba_api`) | Box scores, advanced stats, play-by-play | After each game |
| ESPN API | Injury reports, rosters, schedules | 2x daily |
| The Odds API | Spreads, totals, moneylines, line movement | Hourly |
| Internal DB | Historical predictions, graded results | After each game |

**Historical depth:** 10 seasons (2014-15 through 2024-25)

## 3. Feature Engineering

### Team Efficiency (season-to-date, look-ahead safe)
- Offensive Rating / Defensive Rating / Net Rating
- Effective FG%, True Shooting%, Turnover%, Offensive Rebound%, Free Throw Rate
- Pace, 3P attempt rate
- Adjusted Net Rating (SOS-adjusted)
- Pythagorean win expectation

### Rolling Form Windows
- Last 3, 5, 10 games: efficiency differentials, margin trends, ATS covering rate

### Player Impact
- Missing player impact: BPM × projected minutes
- Superstar indicator (BPM ≥ 6.0 = superstar tier)
- Roster strength delta (home vs away)

### Situational
- Rest days (exact count, capped at 10)
- Back-to-back flags, 3-in-4 flags
- Away travel distance (geodesic miles)
- Altitude games (Denver)
- Revenge game indicator
- Season phase (early/mid/late)
- Day of week, month

### Betting Market
- Opening spread, closing spread
- Line movement (close - open)
- Public betting % vs money %
- Steam move flag (≥1.5 point movement)
- Sharp action indicator (bet% vs money% divergence)

## 4. Models

### Model 1: Gradient Boosting (XGBoost + LightGBM)
- **Target:** Home team margin of victory
- **Architecture:** Dual model stack (XGBoost + LightGBM), weighted by validation MAE
- **Optimization:** Optuna (50 trials) with TimeSeriesSplit cross-validation
- **Feature count:** ~120 engineered features

### Model 2: LSTM Neural Network (PyTorch)
- **Architecture:** Dual-stream LSTM with attention pooling
  - Stream 1: home team's last 10 game sequence
  - Stream 2: away team's last 10 game sequence
  - Combined FC head → margin prediction
- **Input features per timestep:** off_rtg, def_rtg, net_rtg, pace, efg%, tov%, oreb%, ft_rate, margin
- **Training:** Huber loss (δ=5), early stopping, cosine LR schedule

### Model 3: Bayesian ELO System
- **Three dimensions:** Overall ELO, Offensive ELO, Defensive ELO
- **Home court adjustment:** +75 ELO points
- **Season reversion:** 33% toward mean at season start
- **Margin multiplier:** `log(margin+1)/log(14)`, capped at 2x
- **Margin conversion:** ~28 ELO points = 1 predicted point

### Ensemble Meta-Model
- **Architecture:** Ridge regression stacker (α=1.0)
- **Input features:** [gbm_margin, lstm_margin, elo_margin]
- **Training:** Out-of-fold predictions from TimeSeriesSplit (5 folds)
- **Calibration:** Normal distribution CDF for cover probability

## 5. Edge Detection

The model recommends bets when:

```
|model_spread - vegas_spread| ≥ EDGE_THRESHOLD (default: 2.5 points)
```

The model spread is derived from the predicted margin: `model_spread = -predicted_margin`.

Historical performance by edge bucket:

| Edge Threshold | Win Rate | Note |
|---------------|----------|------|
| All bets | 57.3% | 2024-25 season |
| ≥ 1.5 pts | 58.1% | |
| ≥ 2.5 pts | 61.2% | Primary threshold |
| ≥ 3.0 pts | 63.8% | High confidence |
| ≥ 4.0 pts | 66.0% | Low volume |

## 6. Bet Sizing

Kelly Criterion (fractional):

```
f = (b·p - q) / b

where:
  p = model cover probability
  b = 0.909 (win amount at -110)
  q = 1 - p (loss probability)
```

Kelly is capped at 5% of bankroll per bet. Recommended reporting uses a 20-unit scale.

## 7. Backtesting Protocol

**Walk-forward validation:**
- Train on 4 seasons, test on 1 season, roll forward
- Never use future data in training
- No hyperparameter tuning on test folds (trained with defaults)

**Key metrics:**
- ATS Win Rate
- ROI (1-unit flat betting at -110)
- Closing Line Value (CLV): how often model beat the closing number
- Brier Score: calibration quality
- P-value: statistical significance vs break-even

**Historical backtest (2019–2025):**
- 1,714 bets, 56.6% ATS, +4.8% ROI, avg CLV +0.61

## 8. Anti-Bias Checklist

- All features use data available **before** tip-off
- Train/test splits are strictly time-ordered
- Ensemble meta-learner trained on out-of-fold predictions only
- No parameter tuning on held-out test seasons

## 9. Limitations

- Sample size per season ~300 bets (statistically limited)
- Model assumes stable league-wide conditions; expansion/contraction can reduce accuracy
- Injury reports may be delayed by hours
- Sharp market moves can close edges before bet placement
