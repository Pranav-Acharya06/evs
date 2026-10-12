from __future__ import annotations

import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/health"

st.set_page_config(page_title="SWMBS Dashboard", layout="wide")

with st.sidebar:
    st.markdown("## Workspaces")
    workspace = st.radio("Choose a workspace", ["BBMP Workspace", "EVS Analysis", "NGO Workspace"], index=0)
    if workspace != "BBMP Workspace":
        st.info("Switch to the relevant workspace to continue operations.")

st.title("🛠️ SWMBS Operations Dashboard")
st.caption("Dispatch readiness, zone prioritisation, and cleanup assignment tracking.")

try:
    response = requests.get(API_URL, timeout=10)
    response.raise_for_status()
    st.caption(response.json().get("status", "ok"))
except Exception:
    st.caption("Backend health endpoint not yet connected; local preview is active.")

col1, col2, col3 = st.columns(3)
col1.metric("Critical Zones", "7")
col2.metric("Crew Assignments", "14")
col3.metric("Avg SLA", "3.4h")

st.subheader("Operational hotspot list")
heatmap = [
    {"Segment": "S-104", "GDI": 18.6, "Grade": "Very Dirty", "Status": "Dispatch ready"},
    {"Segment": "S-207", "GDI": 13.4, "Grade": "Dirty", "Status": "Assigned"},
    {"Segment": "S-312", "GDI": 9.2, "Grade": "Moderate", "Status": "Monitoring"},
]
st.dataframe(heatmap, use_container_width=True)

st.subheader("Priority queue")
queue = [
    {"Zone": "Zone A", "Waste Type": "Wet", "Priority": "Critical", "ETA": "45 min"},
    {"Zone": "Zone B", "Waste Type": "Dry", "Priority": "High", "ETA": "1.5h"},
    {"Zone": "Zone C", "Waste Type": "E-waste", "Priority": "High", "ETA": "2h"},
]
st.dataframe(queue, use_container_width=True)
