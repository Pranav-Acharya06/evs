from __future__ import annotations

import json

import pandas as pd
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="EVS Citizen Portal", page_icon="🌿", layout="wide")
st.title("🌿 EVS Citizen Portal")
st.caption("Submit roadside waste evidence, view your incidents, and follow cleanup progress in Bengaluru.")

with st.sidebar:
    st.header("Citizen Login")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        try:
            response = requests.post(f"{API_BASE}/auth/login", json={"email": email, "password": password}, timeout=10)
            response.raise_for_status()
            user = response.json()["user"]
            if user["role"] != "citizen":
                st.error("This portal requires a citizen account.")
            else:
                st.session_state.token = response.json()["access_token"]
                st.session_state.user = user
                st.success("Logged in")
        except requests.HTTPError as exc:
            detail = exc.response.json().get("detail", str(exc)) if exc.response is not None else str(exc)
            st.error(detail)
        except Exception as exc:
            st.error(f"API unavailable: {exc}")
    with st.expander("Create citizen account"):
        new_email = st.text_input("New email", key="new_citizen_email")
        new_password = st.text_input("New password", type="password", key="new_citizen_password")
        if st.button("Register", key="register_citizen"):
            try:
                response = requests.post(f"{API_BASE}/auth/register", json={"email": new_email, "password": new_password, "role": "citizen"}, timeout=10)
                response.raise_for_status()
                st.success("Account created. Log in above.")
            except requests.HTTPError as exc:
                st.error(exc.response.json().get("detail", str(exc)) if exc.response is not None else str(exc))
            except Exception as exc:
                st.error(f"API unavailable: {exc}")

token = st.session_state.get("token")
if not token:
    st.info("Log in with a citizen account to upload a report.")
    st.stop()

headers = {"Authorization": f"Bearer {token}"}
st.subheader("Upload roadside waste evidence")
image = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
left, right = st.columns(2)
with left:
    latitude = st.number_input("Latitude (optional)", value=0.0, format="%.6f")
with right:
    longitude = st.number_input("Longitude (optional)", value=0.0, format="%.6f")
if image is not None:
    st.image(image, caption="Evidence preview", use_container_width=True)
    if st.button("Submit report", type="primary"):
        try:
            response = requests.post(f"{API_BASE}/reports/upload", headers=headers, files={"image": (image.name, image.getvalue(), image.type)}, data={"latitude": latitude or "", "longitude": longitude or "", "item_counts": json.dumps({})}, timeout=60)
            response.raise_for_status()
            st.success(f"Incident #{response.json()['incident']['id']} submitted to BBMP dispatch.")
        except requests.HTTPError as exc:
            st.error(exc.response.json().get("detail", str(exc)) if exc.response is not None else str(exc))
        except Exception as exc:
            st.error(f"Could not submit report: {exc}")

st.subheader("My Bengaluru reports")
try:
    response = requests.get(f"{API_BASE}/incidents", headers=headers, timeout=10)
    response.raise_for_status()
    incidents = response.json().get("incidents", [])
    st.dataframe(pd.DataFrame(incidents), use_container_width=True, hide_index=True)
    points = pd.DataFrame([{"lat": row["latitude"], "lon": row["longitude"]} for row in incidents if row.get("latitude") is not None and row.get("longitude") is not None])
    if not points.empty:
        st.subheader("Bengaluru incident map")
        st.map(points, zoom=11)
except Exception as exc:
    st.warning(f"Could not load incidents: {exc}")
