from __future__ import annotations

import streamlit as st
import requests
import pandas as pd

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="NGO Dashboard", layout="wide")

with st.sidebar:
    st.markdown("## Workspaces")
    workspace = st.radio("Choose a workspace", ["NGO Workspace", "EVS Analysis", "BBMP Workspace"], index=0)
    if workspace == "EVS Analysis":
        st.info("Open the EVS app to perform image uploads and GDI analysis.")
    st.markdown("### Volunteer Login")
    email = st.text_input("Volunteer email", key="ngo_email")
    password = st.text_input("Password", type="password", key="ngo_password")
    if st.button("Login", key="ngo_login"):
        try:
            response = requests.post(f"{API_BASE}/auth/login", json={"email": email, "password": password}, timeout=10)
            response.raise_for_status()
            st.session_state.ngo_token = response.json()["access_token"]
        except Exception as exc:
            st.error(f"Login failed: {exc}")

st.title("🧹 NGO Waste Dashboard")
st.caption("Volunteer coordination and cleanup prioritisation for community action.")

try:
    response = requests.get(f"{API_BASE}/summary", timeout=10)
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
if st.session_state.get("ngo_token"):
    try:
        response = requests.get(f"{API_BASE}/incidents", headers={"Authorization": f"Bearer {st.session_state.ngo_token}"}, timeout=10)
        if response.ok and response.json().get("incidents"):
            zone_data = [{"Zone": row.get("ward_id") or "Unassigned", "Dry": "—", "Wet": "—", "E-Waste": row["cri"], "Priority": row["cri_band"]} for row in response.json()["incidents"]]
    except Exception:
        pass
st.dataframe(zone_data, use_container_width=True)

live_points = pd.DataFrame([{"lat": row.get("latitude"), "lon": row.get("longitude")} for row in (response.json().get("incidents", []) if 'response' in locals() and response.ok else []) if row.get("latitude") is not None and row.get("longitude") is not None])
st.subheader("Bengaluru volunteer map")
if not live_points.empty:
    st.map(live_points, zoom=11)
else:
    st.info("Log in and load GPS-tagged incidents to populate the Bengaluru map.")

st.subheader("Volunteer tasks")
tasks = [
    {"Task": "Drain clean-up", "Type": "Wet Waste", "Volunteers": 4, "Status": "Open"},
    {"Task": "E-waste pickup", "Type": "E-waste", "Volunteers": 2, "Status": "In progress"},
    {"Task": "Street sweep", "Type": "Dry waste", "Volunteers": 6, "Status": "Scheduled"},
]
st.dataframe(tasks, use_container_width=True)
