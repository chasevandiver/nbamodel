# 🏀 NBA Betting Model — Professional ATS Prediction System

A production-grade, machine learning-powered NBA against-the-spread prediction engine built for long-term edge over Vegas closing lines.

**Target Performance:** 55–58% ATS win rate long-term

---

## Architecture Overview

```
nba-model/
├── data/                    # Raw + processed datasets
├── features/                # Feature engineering modules
├── models/                  # Model definitions + saved weights
├── training/                # Training scripts + experiments
├── predictions/             # Daily prediction outputs (JSON)
├── backtesting/             # Backtest engine + reports
├── scripts/                 # Automation + CLI tools
└── webapp/                  # Next.js frontend dashboard
```

---

## Model Architecture: Multi-Model Ensemble

| Model | Role | Output |
|---|---|---|
| **XGBoost** | Gradient boosting on tabular features | Margin prediction |
| **LightGBM** | Fast GBDT, categorical features | ATS probability |
| **LSTM** | Time-series team form | Momentum signal |
| **Bayesian ELO** | Rating system | Team strength prior |
| **Meta-Ensemble** | Stacks all models | Final prediction |

---

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env          # Add API keys
python scripts/ingest_historical.py --seasons 2014-2025
python features/build_features.py
python training/train_all.py
python backtesting/run_backtest.py --start 2020 --end 2025
python scripts/daily_pipeline.py
```

Web dashboard:
```bash
cd webapp && npm install && npm run dev
```

## Daily Cron
```cron
0 10 * * * /path/to/venv/bin/python /path/to/scripts/daily_pipeline.py
```
