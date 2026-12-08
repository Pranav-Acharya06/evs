from __future__ import annotations

import json
import os
import socket

import pandas as pd
import requests
import streamlit as st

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

st.set_page_config(page_title="EVS Civic Portal", page_icon="EVS", layout="wide")


def api(method: str, path: str, token: str | None = None, **kwargs):
    headers = kwargs.pop("headers", {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return requests.request(method, f"{API_BASE}{path}", headers=headers, verify=API_VERIFY, timeout=60, **kwargs)


def error_text(exc: Exception) -> str:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        try:
            return exc.response.json().get("detail", str(exc))
        except ValueError:
            return str(exc)
    return str(exc)


ROLE_INFO = {
    "citizen": ("Citizen", "Report roadside waste, use phone GPS/camera capture, and follow your incidents.", "citizen-dashboard"),
    "bbmp_officer": ("BBMP Officer", "Review hotspots, assign crews, and close verified incidents.", "bbmp-dashboard"),
    "volunteer": ("NGO Volunteer", "Take up open cleanup tasks and report progress to BBMP.", "ngo-dashboard"),
    "bbmp_worker": ("BBMP Employee", "Claim municipal cleanup tasks and report completion to a BBMP officer.", "employee-dashboard"),
    "analysis": ("EVS Analysis", "Run image/video detection, GDI, CRI, and tracking analysis.", "analysis-dashboard"),
}


def go(page: str):
    st.query_params["page"] = page
    st.rerun()


def landing_page():
    st.title("EVS Civic Platform")
    st.subheader("Bengaluru waste intelligence and civic response")
    st.write("Choose the portal that matches your role. Each portal has its own login and protected workspace.")
    cards = st.columns(4)
    for column, (role, (label, description, route)) in zip(cards, ROLE_INFO.items()):
        with column:
            st.markdown(f"### {label}")
            st.caption(description)
            if st.button(f"Open {label}", key=f"home_{role}", use_container_width=True):
                go(f"{role}-login")
    st.divider()
    st.info("Phone live capture is opened separately on a phone connected to the laptop's Wi-Fi. It feeds the Citizen and operations workspaces through a session ID.")


def login_page(role: str):
    label, description, dashboard = ROLE_INFO[role]
    st.title(f"{label} login")
    st.caption(description)
    if st.button("← Back to EVS home", key=f"back_{role}"):
        go("home")
    left, center, right = st.columns([1, 2, 1])
    with center:
        email = st.text_input("Email", key=f"login_email_{role}")
        password = st.text_input("Password", type="password", key=f"login_password_{role}")
        if st.button(f"Login as {label}", type="primary", key=f"login_{role}", use_container_width=True):
            if not email.strip() or not password:
                st.error("Enter both email and password.")
            else:
                try:
                    response = api("POST", "/auth/login", json={"email": email.strip(), "password": password})
                    response.raise_for_status()
                    payload = response.json()
                    actual_role = payload.get("user", {}).get("role")
                    if role != "analysis" and actual_role != role:
                        st.error(f"This account is a {actual_role or 'different'} account. Use the matching login page.")
                    else:
                        st.session_state.portal_token = payload["access_token"]
                        st.session_state.portal_user = payload["user"]
                        go(dashboard)
                except Exception as exc:
                    st.error(f"Login failed: {error_text(exc)}")
        if role in {"citizen", "volunteer"}:
            with st.expander(f"Create {label.lower()} account"):
                new_email = st.text_input("New email", key=f"new_email_{role}")
                new_password = st.text_input("New password", type="password", key=f"new_password_{role}")
                if st.button("Create account", key=f"create_{role}"):
                    try:
                        response = api("POST", "/auth/register", json={"email": new_email.strip(), "password": new_password, "role": role})
                        response.raise_for_status()
                        st.success("Account created. Login above.")
                    except Exception as exc:
                        st.error(f"Could not create account: {error_text(exc)}")


def authenticated_nav(user: dict):
    with st.sidebar:
        st.markdown("### EVS Civic Platform")
        st.caption(f"Signed in as {user.get('email')} · {user.get('role')}")
        if st.button("Home", key="nav_home"):
            go("home")
        if st.button("Log out", key="nav_logout"):
            st.session_state.pop("portal_token", None)
            st.session_state.pop("portal_user", None)
            go("home")


def incident_frame(incidents: list[dict]):
    if not incidents:
        st.info("No incidents are available yet.")
        return
    st.dataframe(pd.DataFrame(incidents), use_container_width=True, hide_index=True)
    points = pd.DataFrame([{"lat": x["latitude"], "lon": x["longitude"]} for x in incidents if x.get("latitude") is not None and x.get("longitude") is not None])
    if not points.empty:
        st.subheader("Bengaluru incident map")
        st.map(points, zoom=11)


def profile_panel(token: str, user: dict):
    with st.expander("My profile, badges, and notifications"):
        try:
            payload = api("GET", "/me/profile", token).json()
            profile = payload.get("profile") or {}
            display_name = st.text_input("Display name", value=profile.get("display_name", ""), key="profile_display_name")
            username = st.text_input("Username", value=profile.get("username", ""), key="profile_username")
            bio = st.text_area("Bio", value=profile.get("bio", ""), key="profile_bio")
            organization = st.text_input("Organization / department", value=profile.get("organization") or "", key="profile_org")
            discoverable = st.checkbox("Appear in verified user search", value=bool(profile.get("discoverable")), key="profile_discoverable")
            photo = st.file_uploader("Profile photo", type=["jpg", "jpeg", "png"], key="profile_photo")
            if st.button("Save profile", key="save_profile"):
                response = api("PATCH", "/me/profile", token, json={"display_name": display_name, "username": username, "bio": bio, "organization": organization, "discoverable": discoverable})
                response.raise_for_status()
                if photo is not None:
                    photo_response = api("POST", "/me/profile/photo", token, files={"photo": (photo.name, photo.getvalue(), photo.type)})
                    photo_response.raise_for_status()
                st.success("Profile updated")
                st.rerun()
            st.write({"Verified": bool(profile.get("verified")), "Certificates": len(payload.get("certificates", [])), "Badges": [x.get("badge_name") for x in payload.get("badges", [])]})
            certificates = payload.get("certificates", [])
            if certificates:
                st.caption("BBMP completion certificates")
                st.dataframe(certificates, hide_index=True, use_container_width=True)
            notifications = api("GET", "/notifications", token).json().get("notifications", [])
            if notifications:
                st.dataframe(notifications[:10], hide_index=True, use_container_width=True)

            with st.expander("Verified community search and messaging"):
                query = st.text_input("Search NGO workers or discoverable citizens", key="community_search_query")
                if st.button("Search profiles", key="community_search_button") and len(query.strip()) >= 2:
                    response = api("GET", "/users/search", token, params={"q": query.strip()})
                    response.raise_for_status()
                    matches = response.json().get("profiles", [])
                    if matches:
                        labels = [f"{item.get('display_name') or item.get('username')} · {item.get('organization') or 'Community'}" for item in matches]
                        selected = st.selectbox("Choose a verified profile", range(len(matches)), format_func=lambda i: labels[i], key="community_recipient")
                        message = st.text_area("Message", key="community_message")
                        if st.button("Send message", key="community_send_message"):
                            if not message.strip():
                                st.error("Enter a message first.")
                            else:
                                send = api("POST", "/messages", token, json={"recipient_id": matches[selected]["user_id"], "body": message.strip()})
                                send.raise_for_status()
                                st.success("Message sent and notification created.")
                    else:
                        st.info("No discoverable profiles matched that search.")
        except Exception as exc:
            st.warning(f"Profile service unavailable: {error_text(exc)}")


def citizen_view(token: str):
    st.title("Citizen workspace")
    st.caption("Connect a phone on the same Wi-Fi for live camera/GPS detection, or use the fallback upload below.")
    profile_panel(token, st.session_state["portal_user"])
    st.subheader("Live phone capture")
    current_mobile_url = mobile_url()
    st.info(f"On your phone, open {current_mobile_url}. Allow camera and GPS, capture one frame, then copy its Session ID here.")
    st.code(current_mobile_url, language="text")
    phone_session = st.text_input("Phone session ID (after capture)", key="citizen_phone_session")
    if st.button("Load live phone incident", key="citizen_phone_refresh") and phone_session.strip():
        try:
            phone_response = api("GET", "/demo/latest", params={"session_id": phone_session.strip()})
            phone_response.raise_for_status()
            live = phone_response.json()
            if live.get("status") == "waiting":
                st.warning("That session has not uploaded a capture yet.")
            else:
                st.success(f"Phone incident #{live.get('incident_id')} loaded · status {live.get('status')}")
                st.dataframe([{"Field": key, "Value": value} for key, value in live.items() if key not in {"detection_details", "classes"}], hide_index=True, use_container_width=True)
                if live.get("latitude") is not None and live.get("longitude") is not None:
                    st.map(pd.DataFrame([{"lat": live["latitude"], "lon": live["longitude"]}]), zoom=15)
        except Exception as exc:
            st.error(f"Could not load phone session: {error_text(exc)}")
    st.divider()
    st.subheader("Fallback manual upload")
    image = st.file_uploader("Upload roadside evidence", type=["jpg", "jpeg", "png", "webp"])
    left, right = st.columns(2)
    latitude = left.number_input("Latitude (optional)", value=0.0, format="%.6f")
    longitude = right.number_input("Longitude (optional)", value=0.0, format="%.6f")
    if image is not None:
        st.image(image, caption="Evidence preview", use_container_width=True)
        if st.button("Submit report", type="primary"):
            try:
                response = api("POST", "/reports/upload", token, files={"image": (image.name, image.getvalue(), image.type)}, data={"latitude": latitude or "", "longitude": longitude or "", "item_counts": json.dumps({})})
                response.raise_for_status()
                st.success(f"Incident #{response.json()['incident']['id']} submitted to dispatch.")
            except Exception as exc:
                st.error(f"Could not submit report: {error_text(exc)}")
    try:
        response = api("GET", "/incidents", token)
        response.raise_for_status()
        st.subheader("My reports")
        incident_frame(response.json().get("incidents", []))
    except Exception as exc:
        st.warning(f"Could not load reports: {error_text(exc)}")


def operations_view(token: str, role: str, workspace: str):
    title = {"BBMP Workspace": "BBMP operations", "NGO Workspace": "NGO volunteer workspace", "BBMP Employee Workspace": "BBMP employee workspace"}.get(workspace, "Operations workspace")
    st.title(title)
    st.caption("Live incidents, GPS hotspots, assignments, and resolution tracking.")
    profile_panel(token, st.session_state["portal_user"])
    try:
        response = api("GET", "/incidents", token)
        response.raise_for_status()
        incidents = response.json().get("incidents", [])
    except Exception as exc:
        st.error(f"Could not load incidents: {error_text(exc)}")
        incidents = []
    st.subheader("Incident queue")
    incident_frame(incidents)
    if not incidents:
        return
    phone_session = st.text_input("Phone session ID (optional)", key=f"ops_phone_session_{workspace}")
    if st.button("Load phone hotspot", key=f"ops_phone_load_{workspace}") and phone_session.strip():
        try:
            phone_response = api("GET", "/demo/latest", params={"session_id": phone_session.strip()})
            phone_response.raise_for_status()
            live = phone_response.json()
            if live.get("latitude") is not None and live.get("longitude") is not None:
                st.success(f"Phone hotspot located · Incident #{live.get('incident_id')} · {live.get('status')}")
                st.map(pd.DataFrame([{"lat": live["latitude"], "lon": live["longitude"]}]), zoom=15)
            else:
                st.warning("No uploaded GPS capture was found for that session yet.")
        except Exception as exc:
            st.error(f"Could not load phone session: {error_text(exc)}")
    options = {f"Incident #{x['id']} · {x['status']}": x for x in incidents}
    selected = st.selectbox("Select incident", list(options))
    incident = options[selected]
    st.write({"Incident": incident["id"], "Status": incident["status"], "Ward": incident.get("ward_id"), "CRI": incident.get("cri"), "GPS": f"{incident.get('latitude')}, {incident.get('longitude')}"})
    try:
        assignment_response = api("GET", f"/incidents/{incident['id']}/assignments", token)
        assignment_response.raise_for_status()
        assignments = assignment_response.json().get("assignments", [])
        st.dataframe(assignments or [{"assignee": "No crew assigned yet"}], hide_index=True, use_container_width=True)
    except Exception as exc:
        st.caption(f"Assignment history unavailable: {error_text(exc)}")
    if incident["status"] == "Resolved":
        st.success("This incident is resolved. Assignment controls are disabled; a new report will create a new incident.")
        return
    if role in {"volunteer", "bbmp_worker"}:
        if incident["status"] == "Open":
            worker_label = "NGO account" if role == "volunteer" else "BBMP employee account"
            st.info(f"Claim this open task to assign it to your {worker_label}.")
            if st.button("Take up this task", type="primary", key=f"claim_{incident['id']}"):
                try:
                    result = api("POST", f"/incidents/{incident['id']}/assign", token, data={"assignee": st.session_state["portal_user"]["email"]})
                    result.raise_for_status()
                    st.success("Task taken up. The incident is now Assigned to your NGO account.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not take up task: {error_text(exc)}")
        else:
            st.info("This task is assigned. Complete the cleanup and notify BBMP; only a BBMP officer can mark it resolved.")
            if st.button("Generate mobile cleanup-proof link", key=f"closeout_link_{incident['id']}"):
                try:
                    result = api("POST", f"/incidents/{incident['id']}/closeout-session", token)
                    result.raise_for_status()
                    closeout = result.json()
                    link = mobile_url().replace("/mobile", "/mobile/closeout") + f"?incident_id={incident['id']}&worker_session={closeout['token']}"
                    st.session_state[f"closeout_url_{incident['id']}"] = link
                except Exception as exc:
                    st.error(f"Could not create mobile cleanup link: {error_text(exc)}")
            if st.session_state.get(f"closeout_url_{incident['id']}"):
                st.success("Open this link on a phone connected to the same Wi-Fi. It expires in 15 minutes and accepts one final image.")
                st.code(st.session_state[f"closeout_url_{incident['id']}"], language="text")
    else:
        assignee = st.text_input("Crew email or Telegram chat ID", key=f"assignee_{incident['id']}")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Assign another crew", key=f"assign_{incident['id']}"):
                try:
                    result = api("POST", f"/incidents/{incident['id']}/assign", token, data={"assignee": assignee})
                    result.raise_for_status()
                    st.success(f"Assigned {assignee}. Multiple assignments are allowed until resolution.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Assignment failed: {error_text(exc)}")
        with col2:
            can_resolve = incident["status"] == "Assigned"
            if st.button("Mark resolved", key=f"resolve_{incident['id']}", disabled=not can_resolve):
                try:
                    result = api("PATCH", f"/incidents/{incident['id']}/status", token, params={"status": "Resolved"})
                    result.raise_for_status()
                    st.success("Incident resolved")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Resolution failed: {error_text(exc)}")
            if not can_resolve:
                st.caption("Assign at least one crew before resolving.")


def analysis_view():
    st.title("EVS analysis workspace")
    st.caption("Use the existing EVS analysis dashboard for image/video inference, GDI, CRI, and tracking.")
    st.info("This unified workspace is the role-based entrypoint. The original analysis app remains available unchanged for the detailed inference UI.")


page = st.query_params.get("page", "home")
token = st.session_state.get("portal_token")
user = st.session_state.get("portal_user")

if page.endswith("-login"):
    login_role = page.removesuffix("-login")
    if login_role in ROLE_INFO:
        login_page(login_role)
    else:
        go("home")
elif not token or not user:
    landing_page()
else:
    authenticated_nav(user)
    role = user["role"]
    if page == "citizen-dashboard" and role == "citizen":
        citizen_view(token)
    elif page == "bbmp-dashboard" and role == "bbmp_officer":
        operations_view(token, role, "BBMP Workspace")
    elif page == "ngo-dashboard" and role == "volunteer":
        operations_view(token, role, "NGO Workspace")
    elif page == "employee-dashboard" and role == "bbmp_worker":
        operations_view(token, role, "BBMP Employee Workspace")
    elif page == "analysis-dashboard":
        analysis_view()
    elif page == "home":
        st.title("EVS Civic Platform")
        st.success(f"Welcome back, {user.get('email')}")
        if role == "citizen" and st.button("Open Citizen Dashboard", type="primary"):
            go("citizen-dashboard")
        elif role == "bbmp_officer" and st.button("Open BBMP Dashboard", type="primary"):
            go("bbmp-dashboard")
        elif role == "volunteer" and st.button("Open NGO Dashboard", type="primary"):
            go("ngo-dashboard")
        elif role == "bbmp_worker" and st.button("Open Employee Dashboard", type="primary"):
            go("employee-dashboard")
        if st.button("Open EVS Analysis"):
            go("analysis-dashboard")
    else:
        go("home")
