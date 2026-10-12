from __future__ import annotations

import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/summary"

st.set_page_config(page_title="NGO Dashboard", layout="wide")

with st.sidebar:
    st.markdown("## Workspaces")
    workspace = st.radio("Choose a workspace", ["NGO Workspace", "EVS Analysis", "BBMP Workspace"], index=0)
    if workspace == "EVS Analysis":
        st.info("Open the EVS app to perform image uploads and GDI analysis.")

st.title("🧹 NGO Waste Dashboard")
st.caption("Volunteer coordination and cleanup prioritisation for community action.")

try:
    response = requests.get(API_URL, timeout=10)
    response.raise_for_status()
    st.caption(response.json().get("message", "Service active"))
except Exception:
    st.caption("Backend summary service not yet connected; local preview is active.")

col1, col2, col3 = st.columns(3)
col1.metric("Hotspots", "12")
col2.metric("Volunteers", "48")
col3.metric("Tasks Closed", "89")

st.subheader("Cleanup priority zones")
zone_data = [
    {"Zone": "MG Road", "Dry": 42, "Wet": 15, "E-Waste": 3, "Priority": "High"},
    {"Zone": "Koramangala", "Dry": 31, "Wet": 22, "E-Waste": 5, "Priority": "Medium"},
    {"Zone": "Indiranagar", "Dry": 17, "Wet": 11, "E-Waste": 1, "Priority": "Low"},
]
st.dataframe(zone_data, use_container_width=True)

st.subheader("Volunteer tasks")
tasks = [
    {"Task": "Drain clean-up", "Type": "Wet Waste", "Volunteers": 4, "Status": "Open"},
    {"Task": "E-waste pickup", "Type": "E-waste", "Volunteers": 2, "Status": "In progress"},
    {"Task": "Street sweep", "Type": "Dry waste", "Volunteers": 6, "Status": "Scheduled"},
]
st.dataframe(tasks, use_container_width=True)
