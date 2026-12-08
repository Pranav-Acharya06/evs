from __future__ import annotations

import os
import socket

import streamlit as st
import requests
import pandas as pd

API_BASE = os.getenv("EVS_API_BASE", "https://127.0.0.1:8000")
API_VERIFY = os.getenv("EVS_API_VERIFY", "0") == "1"


def mobile_url() -> str:
    override = os.getenv("EVS_MOBILE_URL")
    if override:
        return override
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 1))
        ip = sock.getsockname()[0]
    except OSError:
        ip = "127.0.0.1"
    finally:
        sock.close()
    return f"https://{ip}:8000/mobile"

st.set_page_config(page_title="SWMBS Dashboard", layout="wide")

with st.sidebar:
    st.markdown("## Workspaces")
    workspace = st.radio("Choose a workspace", ["BBMP Workspace", "EVS Analysis", "NGO Workspace"], index=0)
    if workspace != "BBMP Workspace":
        st.info("Switch to the relevant workspace to continue operations.")
    st.markdown("### BBMP Login")
    email = st.text_input("Officer email", key="bbmp_email")
    password = st.text_input("Password", type="password", key="bbmp_password")
    if st.button("Login", key="bbmp_login"):
        try:
            response = requests.post(f"{API_BASE}/auth/login", json={"email": email, "password": password}, verify=API_VERIFY, timeout=10)
            response.raise_for_status()
            if response.json().get("user", {}).get("role") != "bbmp_officer":
                st.error("Use a BBMP officer account.")
            else:
                st.session_state.bbmp_token = response.json()["access_token"]
        except Exception as exc:
            st.error(f"Login failed: {exc}")

st.title("🛠️ SWMBS Operations Dashboard")
st.caption("Dispatch readiness, zone prioritisation, and cleanup assignment tracking.")

try:
    response = requests.get(f"{API_BASE}/health", verify=API_VERIFY, timeout=10)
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
if st.session_state.get("bbmp_token"):
    try:
        response = requests.get(f"{API_BASE}/incidents", headers={"Authorization": f"Bearer {st.session_state.bbmp_token}"}, verify=API_VERIFY, timeout=10)
        if response.ok and response.json().get("incidents"):
            heatmap = [{"Segment": f"Incident #{row['id']}", "GDI": row["gdi"], "Grade": row["cri_band"], "Status": row["status"]} for row in response.json()["incidents"]]
    except Exception:
        pass
st.dataframe(heatmap, use_container_width=True)

incident_rows = response.json().get("incidents", []) if 'response' in locals() and response.ok else []
live_points = pd.DataFrame([{"lat": row.get("latitude"), "lon": row.get("longitude")} for row in incident_rows if row.get("latitude") is not None and row.get("longitude") is not None])
st.subheader("Bengaluru live incident map")
if not live_points.empty:
    st.map(live_points, zoom=11)
else:
    st.info("Log in and load GPS-tagged incidents to populate the Bengaluru map.")

st.subheader("Phone live-capture demo")
st.caption(f"Open {mobile_url()} on a phone connected to the same Wi-Fi.")
demo_session = st.text_input("Phone session ID", key="demo_session")
live = None
if demo_session:
    try:
        demo_response = requests.get(f"{API_BASE}/demo/latest", params={"session_id": demo_session}, verify=API_VERIFY, timeout=10)
        demo_response.raise_for_status()
        live = demo_response.json()
        current_incident = next((row for row in incident_rows if row.get("id") == live.get("incident_id")), None)
        if current_incident:
            live = {**live, "status": current_incident.get("status", live.get("status"))}
        if live.get("latitude") is not None and live.get("longitude") is not None:
            st.success("Phone hotspot located from this session")
            st.map(pd.DataFrame([{"lat": live["latitude"], "lon": live["longitude"]}]), zoom=15)
        else:
            st.info("Session found, but it has no GPS coordinates yet.")
    except Exception as exc:
        st.error(f"Phone demo unavailable: {exc}")
if st.button("Refresh phone detection", key="refresh_phone_demo") and demo_session:
    st.rerun()
if live and live.get("status") != "waiting":
    st.dataframe([{"Field": key, "Value": value} for key, value in {"Address": live.get("address"), "Latitude": live.get("latitude"), "Longitude": live.get("longitude"), "Detections": live.get("detections"), "GDI": live.get("gdi"), "CRI": live.get("cri"), "Status": live.get("status"), "Incident": live.get("incident_id")}.items()], hide_index=True, use_container_width=True)

if st.session_state.get("bbmp_token"):
    st.subheader("BBMP action")
    action_incident = st.number_input("Incident ID", min_value=1, step=1, key="action_incident")
    assignee = st.text_input("Crew email or Telegram chat ID", key="action_assignee")
    assign_col, resolve_col = st.columns(2)
    with assign_col:
        if st.button("Assign to crew", key="assign_incident"):
            try:
                result = requests.post(f"{API_BASE}/incidents/{int(action_incident)}/assign", headers={"Authorization": f"Bearer {st.session_state.bbmp_token}"}, data={"assignee": assignee}, verify=API_VERIFY, timeout=15)
                result.raise_for_status()
                st.success("Incident assigned")
            except Exception as exc:
                st.error(f"Assignment failed: {exc}")
    with resolve_col:
        if st.button("Mark resolved", key="resolve_incident"):
            try:
                result = requests.patch(f"{API_BASE}/incidents/{int(action_incident)}/status", headers={"Authorization": f"Bearer {st.session_state.bbmp_token}"}, params={"status": "Resolved"}, verify=API_VERIFY, timeout=15)
                result.raise_for_status()
                st.success("Incident resolved")
            except Exception as exc:
                st.error(f"Resolve failed: {exc}")

st.subheader("Priority queue")
queue = [
    {"Zone": "Zone A", "Waste Type": "Wet", "Priority": "Critical", "ETA": "45 min"},
    {"Zone": "Zone B", "Waste Type": "Dry", "Priority": "High", "ETA": "1.5h"},
    {"Zone": "Zone C", "Waste Type": "E-waste", "Priority": "High", "ETA": "2h"},
]
st.dataframe(queue, use_container_width=True)
