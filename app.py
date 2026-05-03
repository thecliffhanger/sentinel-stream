"""SentinelStream — Real-time Fraud Pattern Detection Dashboard."""

import sys
import os
import time
import threading
from collections import defaultdict
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent))

from src.data_generator import generate_transactions, save_data
from src.detector import FraudDetector, Detection
from src.stream import TransactionStream, StreamEvent

# --- Page Config ---
st.set_page_config(
    page_title="SentinelStream",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Dark theme CSS ---
DARK_CSS = """
<style>
    .main {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .block-container {
        background-color: #161b22;
        border-radius: 12px;
        padding: 20px;
        margin-top: -60px;
    }
    /* Hide default top padding */
    #header {visibility: hidden;}
    .stApp > header {visibility: hidden;}

    .metric-card {
        background: linear-gradient(135deg, #1c2333 0%, #0d1117 100%);
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 8px;
    }
    .fraud-alert {
        background: linear-gradient(90deg, #3d1111 0%, #1c1118 100%);
        border-left: 4px solid #f85149;
        border-radius: 6px;
        padding: 10px 14px;
        margin: 4px 0;
    }
    .legit-txn {
        background: #161b22;
        border-left: 4px solid #238636;
        border-radius: 6px;
        padding: 10px 14px;
        margin: 4px 0;
        opacity: 0.7;
    }
    .brand {
        font-size: 28px;
        font-weight: 800;
        background: linear-gradient(90deg, #58a6ff, #bc8cff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
    }
    .brand-sub {
        font-size: 12px;
        color: #8b949e;
        margin-top: -4px;
    }
    .stat-big {
        font-size: 42px;
        font-weight: 700;
        line-height: 1;
    }
    .stat-label {
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #8b949e;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 10px;
        font-weight: 600;
        text-transform: uppercase;
    }
    .badge-fraud {
        background: #f8514933;
        color: #f85149;
        border: 1px solid #f8514955;
    }
    .badge-legit {
        background: #23863633;
        color: #238636;
        border: 1px solid #23863655;
    }
    div[data-testid="stMetricValue"] {
        font-size: 32px;
    }
    section[data-testid="stSidebar"] {
        display: none;
    }
    .speed-btn {
        background: #21262d;
        border: 1px solid #30363d;
        color: #c9d1d9;
        padding: 6px 14px;
        border-radius: 6px;
        cursor: pointer;
        font-size: 13px;
        margin: 0 2px;
    }
    .speed-btn:hover { background: #30363d; }
    .speed-btn.active { background: #388bfd; color: white; border-color: #388bfd; }
</style>
"""

st.markdown(DARK_CSS, unsafe_allow_html=True)


@st.cache_resource
def init_system():
    """Initialize data, model, and stream."""
    data_path = "data/transactions.csv"
    if not os.path.exists(data_path):
        os.makedirs("data", exist_ok=True)
        df = generate_transactions()
        save_data(df, data_path)

    detector = FraudDetector()
    if not detector.load():
        df = pd.read_csv(data_path)
        detector.train(df)

    stream = TransactionStream(data_path)
    stream.load()
    return detector, stream


def render_topbar(total_txns: int, fraud_count: int, fraud_rate: float,
                  running: bool, speed: float):
    """Render the top navigation bar."""
    col1, col2, col3, col4, col5 = st.columns([2, 1, 1, 2, 2])
    with col1:
        st.markdown('<div class="brand">🛡️ SentinelStream</div>', unsafe_allow_html=True)
        st.markdown('<div class="brand-sub">Real-time Fraud Pattern Detection</div>', unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card" style="text-align:center;">
            <div class="stat-big" style="color:#58a6ff;">{total_txns:,}</div>
            <div class="stat-label">Transactions Processed</div>
        </div>""", unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card" style="text-align:center;">
            <div class="stat-big" style="color:#f85149;">{fraud_count:,}</div>
            <div class="stat-label">Fraud Detected</div>
        </div>""", unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card" style="text-align:center;">
            <div class="stat-big" style="color:#d29922;">{fraud_rate:.2f}%</div>
            <div class="stat-label">Fraud Rate</div>
        </div>""", unsafe_allow_html=True)

    with col5:
        ctrl_col1, ctrl_col2 = st.columns(2)
        with ctrl_col1:
            if running:
                if st.button("⏸ Pause", key="pause_btn", type="secondary"):
                    st.session_state.running = False
            else:
                if st.button("▶ Start", key="start_btn", type="primary"):
                    st.session_state.running = True
        with ctrl_col2:
            if st.button("🔄 Reset", key="reset_btn"):
                st.session_state.running = False
                st.session_state.reset_flag = True

    return col1  # placeholder for speed controls below


def render_speed_controls(speed: float) -> float:
    """Speed control row."""
    cols = st.columns([1] + [1]*4 + [3])
    with cols[1]:
        if st.button("1x", key="s1", disabled=speed==1):
            return 1.0
    with cols[2]:
        if st.button("5x", key="s5", disabled=speed==5):
            return 5.0
    with cols[3]:
        if st.button("10x", key="s10", disabled=speed==10):
            return 10.0
    with cols[4]:
        if st.button("50x", key="s50", disabled=speed==50):
            return 50.0
    return speed


def render_feed(events: list[StreamEvent], max_show: int = 15):
    """Render the live transaction feed."""
    st.markdown('<div style="font-size:16px;font-weight:700;margin-bottom:8px;">📡 Live Transaction Feed</div>', unsafe_allow_html=True)

    if not events:
        st.markdown('<div style="color:#484f58;text-align:center;padding:40px;">Waiting for transactions...</div>', unsafe_allow_html=True)
        return

    show = events[-max_show:]
    html_parts = []
    for ev in reversed(show):
        txn = ev.transaction
        det = ev.detection
        ts = txn["timestamp"].split("T")[1][:8] if "T" in txn["timestamp"] else txn["timestamp"]
        amt = float(txn["amount"])

        if det and det.is_fraud:
            color = "#f85149"
            badge = f'<span class="badge badge-fraud">{det.fraud_type}</span>'
            cls = "fraud-alert"
            score_html = f'<span style="color:#f85149;font-size:11px;">Score: {det.fraud_score:.3f}</span>'
        else:
            color = "#238636"
            badge = '<span class="badge badge-legit">legit</span>'
            cls = "legit-txn"
            score_html = f'<span style="color:#484f58;font-size:11px;">Score: {det.fraud_score:.3f}</span>' if det else ""

        html_parts.append(f'''
        <div class="{cls}">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <span style="font-weight:600;font-size:13px;">{txn["account_id"]}</span>
                    <span style="color:#8b949e;font-size:12px;"> • {ts}</span>
                    <span style="color:#8b949e;font-size:12px;"> • {txn["merchant_category"]}</span>
                    <span style="color:#8b949e;font-size:12px;"> • {txn["merchant_country"]}</span>
                </div>
                <div>
                    <span style="font-weight:700;color:{color};font-size:14px;">${amt:,.2f}</span>
                    {badge}
                    {score_html}
                </div>
            </div>
        </div>''')

    st.markdown("\n".join(html_parts), unsafe_allow_html=True)


def render_dashboard(metrics: dict):
    """Render the center detection dashboard with charts."""
    st.markdown('<div style="font-size:16px;font-weight:700;margin-bottom:8px;">🔍 Detection Analytics</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        # Fraud type breakdown
        fraud_types = metrics.get("fraud_types", {})
        if fraud_types:
            labels = list(fraud_types.keys())
            values = list(fraud_types.values())
            colors = ["#f85149", "#d29922", "#58a6ff", "#bc8cff", "#238636"]
            fig = go.Figure(go.Pie(
                labels=[l.replace("_", " ").title() for l in labels],
                values=values,
                marker_colors=colors[:len(labels)],
                hole=0.5,
                textinfo="label+percent",
                textfont=dict(size=11, color="#c9d1d9"),
            ))
            fig.update_layout(
                paper_bgcolor="#0d1117",
                plot_bgcolor="#0d1117",
                font=dict(color="#c9d1d9"),
                margin=dict(t=10, b=10, l=10, r=10),
                height=280,
                legend=dict(font=dict(size=10), orientation="h", y=-0.1),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown('<div style="color:#484f58;text-align:center;padding:40px;">No fraud detected yet</div>', unsafe_allow_html=True)

    with col2:
        # Detection timeline
        timeline = metrics.get("timeline", [])
        if len(timeline) > 1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=[t[0] for t in timeline],
                y=[t[1] for t in timeline],
                mode="lines+markers",
                line=dict(color="#f85149", width=2),
                marker=dict(color="#f85149", size=4),
                fill="tozeroy",
                fillcolor="rgba(248,81,73,0.1)",
                name="Fraud",
            ))
            # Legit line
            legit_tl = metrics.get("legit_timeline", [])
            if len(legit_tl) > 1:
                fig.add_trace(go.Scatter(
                    x=[t[0] for t in legit_tl],
                    y=[t[1] for t in legit_tl],
                    mode="lines",
                    line=dict(color="#238636", width=1.5),
                    name="Legit",
                ))
            fig.update_layout(
                paper_bgcolor="#0d1117",
                plot_bgcolor="#0d1117",
                font=dict(color="#c9d1d9", size=10),
                margin=dict(t=10, b=40, l=40, r=10),
                height=280,
                xaxis=dict(title="Time", gridcolor="#21262d"),
                yaxis=dict(title="Count", gridcolor="#21262d"),
                legend=dict(font=dict(size=9), orientation="h", y=-0.15),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown('<div style="color:#484f58;text-align:center;padding:40px;">Timeline building up...</div>', unsafe_allow_html=True)

    # Amount distribution
    col3, _ = st.columns(2)
    with col3:
        fraud_amounts = metrics.get("fraud_amounts", [])
        legit_amounts = metrics.get("legit_amounts", [])
        if fraud_amounts or legit_amounts:
            fig = go.Figure()
            if legit_amounts:
                fig.add_trace(go.Histogram(x=legit_amounts[-2000:], name="Legit",
                                           marker_color="#238636", opacity=0.7, nbinsx=30))
            if fraud_amounts:
                fig.add_trace(go.Histogram(x=fraud_amounts[-200:], name="Fraud",
                                           marker_color="#f85149", opacity=0.8, nbinsx=30))
            fig.update_layout(
                barmode="overlay",
                paper_bgcolor="#0d1117",
                plot_bgcolor="#0d1117",
                font=dict(color="#c9d1d9", size=10),
                margin=dict(t=10, b=40, l=40, r=10),
                height=220,
                xaxis=dict(title="Amount ($)", gridcolor="#21262d"),
                yaxis=dict(title="Count", gridcolor="#21262d"),
                legend=dict(font=dict(size=9), orientation="h", y=-0.2),
            )
            st.plotly_chart(fig, use_container_width=True)


def render_analytics(metrics: dict):
    """Render the right analytics panel."""
    st.markdown('<div style="font-size:16px;font-weight:700;margin-bottom:8px;">📊 Analytics</div>', unsafe_allow_html=True)

    # Top flagged accounts
    flagged = metrics.get("flagged_accounts", {})
    if flagged:
        st.markdown('<div style="font-size:13px;font-weight:600;color:#8b949e;margin:8px 0 4px;">🏆 TOP FLAGGED ACCOUNTS</div>', unsafe_allow_html=True)
        top = sorted(flagged.items(), key=lambda x: x[1], reverse=True)[:8]
        for acct, count in top:
            st.markdown(f'''
            <div style="display:flex;justify-content:space-between;padding:4px 8px;background:#161b22;border-radius:4px;margin:2px 0;font-size:13px;">
                <span style="color:#c9d1d9;">{acct}</span>
                <span style="color:#f85149;font-weight:600;">{count} alerts</span>
            </div>''', unsafe_allow_html=True)

    # Geographic distribution
    geo = metrics.get("geo_fraud", {})
    if geo:
        st.markdown('<div style="font-size:13px;font-weight:600;color:#8b949e;margin:12px 0 4px;">🌍 FRAUD BY COUNTRY</div>', unsafe_allow_html=True)
        for country, count in sorted(geo.items(), key=lambda x: x[1], reverse=True)[:8]:
            bar_width = min(count * 4, 100)
            st.markdown(f'''
            <div style="display:flex;align-items:center;gap:8px;padding:3px 0;font-size:12px;">
                <span style="width:30px;color:#8b949e;">{country}</span>
                <div style="flex:1;height:6px;background:#21262d;border-radius:3px;overflow:hidden;">
                    <div style="width:{bar_width}%;height:100%;background:#f85149;border-radius:3px;"></div>
                </div>
                <span style="color:#f85149;font-weight:600;width:30px;text-align:right;">{count}</span>
            </div>''', unsafe_allow_html=True)

    # Confusion display
    tp = metrics.get("true_positives", 0)
    fp = metrics.get("false_positives", 0)
    st.markdown(f'''
    <div style="font-size:13px;font-weight:600;color:#8b949e;margin:12px 0 4px;">📈 MODEL CONFIDENCE</div>
    <div style="display:flex;gap:8px;">
        <div class="metric-card" style="flex:1;text-align:center;">
            <div style="font-size:24px;font-weight:700;color:#238636;">{tp}</div>
            <div class="stat-label">True Positives</div>
        </div>
        <div class="metric-card" style="flex:1;text-align:center;">
            <div style="font-size:24px;font-weight:700;color:#d29922;">{fp}</div>
            <div class="stat-label">False Positives</div>
        </div>
    </div>''', unsafe_allow_html=True)


def main():
    # Initialize state
    if "running" not in st.session_state:
        st.session_state.running = False
    if "reset_flag" not in st.session_state:
        st.session_state.reset_flag = False
    if "events" not in st.session_state:
        st.session_state.events = []
    if "metrics" not in st.session_state:
        st.session_state.metrics = {
            "fraud_types": defaultdict(int),
            "flagged_accounts": defaultdict(int),
            "geo_fraud": defaultdict(int),
            "timeline": [],
            "legit_timeline": [],
            "fraud_amounts": [],
            "legit_amounts": [],
            "true_positives": 0,
            "false_positives": 0,
        }
    if "speed" not in st.session_state:
        st.session_state.speed = 10.0
    if "stream_idx" not in st.session_state:
        st.session_state.stream_idx = 0

    # Init system
    detector, stream = init_system()

    # Handle reset
    if st.session_state.reset_flag:
        stream.reset()
        st.session_state.events = []
        st.session_state.metrics = {
            "fraud_types": defaultdict(int),
            "flagged_accounts": defaultdict(int),
            "geo_fraud": defaultdict(int),
            "timeline": [],
            "legit_timeline": [],
            "fraud_amounts": [],
            "legit_amounts": [],
            "true_positives": 0,
            "false_positives": 0,
        }
        st.session_state.stream_idx = 0
        st.session_state.reset_flag = False

    # Compute metrics summary
    m = st.session_state.metrics
    total = len(st.session_state.events)
    fraud_count = m.get("true_positives", 0) + m.get("false_positives", 0)
    fraud_rate = (fraud_count / total * 100) if total > 0 else 0

    # Top bar
    render_topbar(total, fraud_count, fraud_rate, st.session_state.running, st.session_state.speed)

    # Speed controls
    st.session_state.speed = render_speed_controls(st.session_state.speed)

    # Main content
    left, center, right = st.columns([1.2, 1.5, 1])

    with left:
        render_feed(st.session_state.events)

    with center:
        render_dashboard(m)

    with right:
        render_analytics(m)

    # Stream processing
    if st.session_state.running:
        batch_size = 5
        events_to_add = []
        try:
            for batch in stream.stream(detector, speed=st.session_state.speed, batch_size=batch_size):
                events_to_add.extend(batch)
                break  # Process one batch per frame
        except StopIteration:
            st.session_state.running = False

        for ev in events_to_add:
            st.session_state.events.append(ev)
            det = ev.detection
            txn = ev.transaction

            if det and det.is_fraud:
                m["fraud_types"][det.fraud_type] += 1
                m["flagged_accounts"][txn["account_id"]] += 1
                m["geo_fraud"][txn["merchant_country"]] += 1
                m["fraud_amounts"].append(float(txn["amount"]))

                # Check if it's a true positive
                if txn.get("is_fraud") == "True" or txn.get("is_fraud") == True:
                    m["true_positives"] += 1
                else:
                    m["false_positives"] += 1
            else:
                m["legit_amounts"].append(float(txn["amount"]))

            # Timeline bucket (every 100 transactions)
            idx = len(st.session_state.events)
            if idx % 100 == 0:
                fraud_so_far = sum(m["fraud_types"].values())
                m["timeline"].append((idx, fraud_so_far))
                m["legit_timeline"].append((idx, idx - fraud_so_far))

        # Keep feed manageable
        if len(st.session_state.events) > 200:
            st.session_state.events = st.session_state.events[-200:]

        st.rerun()


if __name__ == "__main__":
    main()
