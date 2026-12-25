"""Interactive Streamlit dashboard for NEXUS SENTINEL AI."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from nexus_sentinel.demo import generate_demo
from nexus_sentinel.detector import train_model
from nexus_sentinel.drift import drift_report
from nexus_sentinel.reporting import build_incident_report

st.set_page_config(page_title="NEXUS SENTINEL AI", page_icon="🛰️", layout="wide")
st.title("🛰️ NEXUS SENTINEL AI")
st.caption("Explainable anomaly detection · data drift intelligence · local-first ML")

with st.sidebar:
    st.header("Control room")
    source = st.radio("Data source", ["Synthetic demo", "Upload CSV"])
    contamination = st.slider("Expected anomaly fraction", 0.01, 0.20, 0.04, 0.01)
    st.caption("Train on a clean baseline window. Synthetic mode separates normal baseline from later incident patterns.")

if source == "Synthetic demo":
    data = generate_demo()
    baseline = data[data["scenario"] == "normal"].copy()
    live = data[data["scenario"] != "normal"].copy()
    st.info("Synthetic lab loaded: the model trains on normal rows and evaluates the injected fault patterns.")
else:
    uploaded = st.file_uploader("Upload telemetry CSV", type=["csv"])
    if uploaded is None:
        st.warning("Upload a CSV with numeric sensor columns to begin.")
        st.stop()
    data = pd.read_csv(uploaded)
    split = st.slider("Baseline training share (%)", 50, 90, 70)
    cut = int(len(data) * split / 100)
    baseline, live = data.iloc[:cut].copy(), data.iloc[cut:].copy()
    if len(baseline) < 30 or len(live) < 10:
        st.error("Please upload at least 40 rows.")
        st.stop()

try:
    model = train_model(baseline, contamination=contamination)
    scored = model.score(live)
    report = build_incident_report(scored, model)
    drift = drift_report(baseline, live, model)
except Exception as exc:
    st.error(f"Could not analyse this dataset: {exc}")
    st.stop()

alerts = int(scored["is_anomaly"].sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows evaluated", f"{len(scored):,}")
c2.metric("Anomaly alerts", f"{alerts:,}")
c3.metric("Alert rate", f"{report['alert_rate_percent']}%")
c4.metric("Signals monitored", len(model.columns))

st.subheader("Anomaly signal")
plot = scored.copy()
plot["row"] = range(len(plot))
fig = px.scatter(plot, x="row", y="anomaly_score", color="is_anomaly",
                 color_discrete_map={True: "#ff4b4b", False: "#36a2eb"},
                 title="Higher score = more unusual relative to baseline")
fig.add_hline(y=model.threshold, line_dash="dash", annotation_text="Alert threshold")
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Feature drift (PSI)")
    drift_fig = px.bar(drift, x="feature", y="psi", color="status",
                       color_discrete_map={"LOW": "#2ca02c", "MODERATE": "#ffb000", "HIGH": "#d62728"})
    drift_fig.add_hline(y=0.10, line_dash="dash")
    drift_fig.add_hline(y=0.25, line_dash="dot")
    st.plotly_chart(drift_fig, use_container_width=True)
    st.dataframe(drift, use_container_width=True, hide_index=True)

with right:
    st.subheader("Detected incidents")
    flagged = scored[scored["is_anomaly"]].copy()
    st.dataframe(flagged.head(100), use_container_width=True, hide_index=True)
    st.download_button("Download incident report (JSON)",
                       data=__import__("json").dumps(report, indent=2),
                       file_name="nexus_sentinel_incidents.json",
                       mime="application/json")

st.subheader("How to interpret")
st.markdown(
    "- **Anomaly score:** larger values mean the Isolation Forest considers the row more unusual.\n"
    "- **PSI:** below 0.10 is treated as low drift, 0.10–0.25 moderate, and 0.25+ high in this demo.\n"
    "- **Feature explanations:** unusual deviations help prioritise investigation; they do not prove root cause."
)
with st.expander("Model details"):
    st.write({"algorithm": "Isolation Forest", "preprocessing": "RobustScaler",
              "training_rows": len(baseline), "features": model.columns,
              "threshold": model.threshold})
