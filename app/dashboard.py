from pathlib import Path

import streamlit as st

from nids.cli import MissingColumnsError, scan_dataframe
from nids.load import load_csvs
from nids.train import load_artifacts

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


# Streamlit reruns this whole file on every click. Caching keeps the model in memory between runs.
@st.cache_resource
def get_model(name: str):
    return load_artifacts(MODEL_DIR, name)


st.title("Network intrusion detector")
st.write("Upload a CSV of network flows. Each one is scored, and every alert comes with its top reasons.")

name = st.selectbox("Model", ["xgb", "rf"])
uploaded = st.file_uploader("CSV of flows", type="csv")
if uploaded is None:
    st.stop()   # nothing to show until there is a file

model, threshold, features = get_model(name)
df = load_csvs([uploaded])
try:
    with st.spinner("Scanning..."):
        result = scan_dataframe(df, model, threshold, features)
except MissingColumnsError as error:
    st.error(str(error))
    st.stop()

alerts = result[result["verdict"] == "attack"].sort_values("score", ascending=False)

left, middle, right = st.columns(3)
left.metric("Flows scanned", f"{len(result):,}")
middle.metric("Attacks", f"{len(alerts):,}")
right.metric("Benign", f"{len(result) - len(alerts):,}")

skipped = len(df) - len(result)
if skipped > 0:
    st.warning(f"Skipped {skipped:,} rows with blank, infinite or non-number values")

if alerts.empty:
    st.success("No attacks flagged.")
    st.stop()

st.subheader("Most common top reason")
# "Bwd Packet Length Std (+9.94)" -> "Bwd Packet Length Std", so the same feature is counted together
reason = alerts["reason_1"].str.rsplit(" (", n=1).str[0]
reason = reason.str.replace("Packet Length", "Pkt Len")   # shorter, so the chart labels fit
counts = reason[reason != ""].value_counts().rename_axis("feature").reset_index(name="alerts")
st.bar_chart(counts, x="feature", y="alerts", horizontal=True, sort="-alerts")

st.subheader("Alerts, highest score first")
# Most useful columns first. The rest are still there if you scroll right.
first = ["score", "reason_1", "reason_2", "reason_3"]
rest = [col for col in alerts.columns if col not in first]
st.dataframe(alerts[first + rest], hide_index=True)