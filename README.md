# 🛡️ SentinelStream

**Real-time Fraud Pattern Detection System**

SentinelStream detects financial fraud in real-time using ML-powered pattern recognition. It simulates a live transaction feed, applies ensemble ML models (Gradient Boosting + Isolation Forest), and visualizes detections on a professional dark-themed dashboard.

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Synthetic   │────▶│   Feature     │────▶│  ML Ensemble    │
│  Data Gen    │     │   Engineer    │     │  (GB + IF)      │
└─────────────┘     └──────────────┘     └────────┬────────┘
                                                   │
┌─────────────┐     ┌──────────────┐     ┌────────▼────────┐
│  Streamlit   │◀────│  Stream       │◀────│  Fraud Score    │
│  Dashboard   │     │  Simulator   │     │  + Type Classify│
└─────────────┘     └──────────────┘     └─────────────────┘
```

## Fraud Patterns Detected

| Pattern | Description |
|---------|-------------|
| **Velocity Attack** | Many transactions from one account in seconds |
| **Location Anomaly** | Impossible travel between countries |
| **CNP Cluster** | Card-not-present burst across merchants |
| **Unusual Amount** | Transaction >> user's historical average |
| **New Device** | Transaction from unrecognized device |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate data and train model (automatic on first run)
python3 src/detector.py

# Launch dashboard
streamlit run app.py
```

## Tech Stack

- **Python 3.11+** — core runtime
- **scikit-learn** — ML models (GradientBoostingClassifier + IsolationForest)
- **Streamlit** — interactive web dashboard
- **Plotly** — interactive charts
- **pandas/numpy** — data processing

## Project Structure

```
sentinel-stream/
├── app.py              # Streamlit dashboard
├── src/
│   ├── data_generator.py  # Synthetic transaction generation
│   ├── features.py        # Feature engineering pipeline
│   ├── detector.py        # ML fraud detection engine
│   └── stream.py          # Real-time stream simulator
├── tests/
│   ├── test_data_generator.py
│   ├── test_features.py
│   └── test_detector.py
├── data/               # Generated CSV (gitignored)
├── models/             # Trained models (gitignored)
├── docs/
│   └── DEMO_SCRIPT.md  # 3-minute demo for judges
└── README.md
```

## Features

- ✅ 50K synthetic transactions with 5 fraud patterns
- ✅ 16 engineered features (rolling windows, behavioral, temporal)
- ✅ Ensemble ML model with real-time scoring
- ✅ Dark professional dashboard with live feed
- ✅ Interactive speed controls (1x–50x)
- ✅ Fraud type classification
- ✅ 15 passing tests

## Self-Contained

No API keys. No external services. Everything runs locally with synthetic data.
