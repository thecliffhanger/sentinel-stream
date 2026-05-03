# Build Status — SentinelStream

## Built: 2026-05-02 22:30 CDT

## Components ✅
- [x] Synthetic data generator (50K transactions, 5 fraud patterns)
- [x] Feature engineering (16 features: rolling windows, behavioral, temporal, location)
- [x] ML detection engine (GradientBoosting + IsolationForest ensemble)
- [x] Stream simulator with configurable speed
- [x] Streamlit dashboard (dark theme, live feed, charts, analytics)
- [x] 15/15 tests passing
- [x] README.md with architecture diagram
- [x] Demo script for judges

## Test Results
```
15 passed, 22 warnings in 11.52s
```

## How to Run
```bash
cd hackathons/sentinel-stream
pip install -r requirements.txt
streamlit run app.py
```

## What a Judge Sees
1. Professional dark-themed dashboard with "SentinelStream" branding
2. Live scrolling transaction feed — green (legit) / red (fraud) with type badges
3. Pie chart of fraud type breakdown
4. Detection timeline chart
5. Amount distribution histogram (legit vs fraud)
6. Top flagged accounts leaderboard
7. Geographic fraud distribution
8. Speed controls (1x/5x/10x/50x) and Start/Pause/Reset
9. True Positive / False Positive counters

## Fraud Patterns Detected
- Velocity attacks (rapid transactions)
- Location anomalies (impossible travel)
- Card-not-present clusters
- Unusual amounts
- New device patterns
