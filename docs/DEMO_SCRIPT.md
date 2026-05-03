# Demo Script — 3 Minutes for Judges

## Setup (30s before demo)
1. `cd sentinel-stream && pip install -r requirements.txt`
2. `streamlit run app.py`
3. Browser opens to dashboard

## Demo Flow (3 min)

### 1. Introduction (15s)
- "This is **SentinelStream** — a real-time fraud detection system that processes financial transactions as a live stream."
- Point to the branding and overall layout.

### 2. Start the Stream (30s)
- Click **▶ Start**
- Watch transactions flowing in the left feed — green = legitimate, red = fraud
- Point out: "Each transaction is scored in real-time by our ensemble ML model."

### 3. Show Detection Patterns (60s)
- Increase speed to **50x** to build up data fast
- Switch back to **5x** to show individual fraud detections
- Highlight a **velocity attack** in the feed (multiple red items from same account)
- Point to the **pie chart** — "Here's the breakdown by fraud type"
- Show the **timeline chart** — "Fraud rate over time"

### 4. Analytics Panel (30s)
- Point to **Top Flagged Accounts** — "These accounts triggered the most alerts"
- Show **Fraud by Country** distribution
- Mention **True Positives vs False Positives** metric

### 5. Technical Differentiators (30s)
- "We use an **ensemble of Gradient Boosting + Isolation Forest** — combining supervised and unsupervised approaches"
- "16 engineered features including rolling windows, behavioral patterns, and location anomalies"
- "Fully self-contained — no API keys, no external services"

### 6. Reset & Summary (15s)
- Click **🔄 Reset** to show clean start
- "50,000 transactions, 5 fraud patterns, real-time ML scoring, zero external dependencies."

## Key Talking Points
- **Real-time**: Transactions scored individually with sliding window context
- **Explainable**: Each fraud detection includes a fraud type classification
- **Accurate**: Ensemble approach combining two complementary ML methods
- **Practical**: Would plug into real transaction streams (Kafka, SQS, etc.)
