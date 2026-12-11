from __future__ import annotations

import json
import base64
import html
import os
import socket
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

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
st.markdown("""
<style>
:root{--evs-bg:#07150f;--evs-panel:#10261a;--evs-panel2:#163522;--evs-line:#2e563b;--evs-text:#f3f7ed;--evs-muted:#a9b7a2;--evs-accent:#b8ef57}
.stApp{background:radial-gradient(circle at 78% -10%,#173b25 0,#07150f 42%);color:var(--evs-text)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1e14,#07150f);border-right:1px solid var(--evs-line)}
[data-testid="stSidebar"] *{color:var(--evs-text)}
h1,h2,h3{letter-spacing:-.02em}.evs-kicker{color:var(--evs-accent);font-size:.78rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase}
html{scroll-behavior:smooth}
.landing-login-cta{text-align:center;margin:18px 0 8px;font-size:1.35rem;font-weight:800;letter-spacing:.02em}
.landing-login-cta a{color:#b8ef57;text-decoration:none}.landing-login-cta a:hover{text-decoration:underline}
.evs-profile{background:linear-gradient(145deg,rgba(22,53,34,.98),rgba(10,31,19,.98));border:1px solid var(--evs-line);border-radius:24px;padding:24px;margin:8px 0 18px;box-shadow:0 16px 45px rgba(0,0,0,.22)}
.evs-avatar{width:112px;height:112px;border-radius:50%;object-fit:cover;border:3px solid var(--evs-accent);background:#234d31;display:flex;align-items:center;justify-content:center;color:var(--evs-accent);font-size:2.1rem;font-weight:800}
.evs-handle{font-size:1.55rem;font-weight:800;color:var(--evs-text)}.evs-name{font-size:1rem;color:var(--evs-muted);margin-top:3px}.evs-bio{font-size:1rem;line-height:1.5;color:var(--evs-text);margin:15px 0 8px;white-space:pre-wrap}
.evs-stat{display:inline-block;margin-right:28px;color:var(--evs-muted)}.evs-stat b{display:block;color:var(--evs-text);font-size:1.25rem}.evs-chip{display:inline-block;border:1px solid #557e43;border-radius:999px;padding:6px 11px;margin:4px 5px 0 0;color:var(--evs-accent);font-size:.86rem;background:#122d1d}
.evs-cert{background:#142f1f;border:1px solid #416c45;border-radius:14px;padding:12px 14px;margin:7px 0;color:var(--evs-text)}.evs-cert small{color:var(--evs-muted)}
div.stButton>button{border:1px solid #527447;border-radius:12px;background:#163522;color:var(--evs-text)}div.stButton>button:hover{border-color:var(--evs-accent);color:var(--evs-accent)}
div.stButton>button[kind="primary"]{background:var(--evs-accent);color:#07150f;border-color:var(--evs-accent)}
[data-baseweb="input"],[data-baseweb="textarea"],[data-baseweb="select"]{background:#0d1e15}
</style>
""", unsafe_allow_html=True)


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


def bengaluru_story() -> None:
    """Render a scrollable Bengaluru greenery story below the landing-page portals."""
    asset_dir = Path(__file__).parent / "assets" / "bengaluru"
    image_files = [
        asset_dir / "tree-lined-road.jpeg",
        asset_dir / "pink-sky.jpeg",
        asset_dir / "cubbon-park.jpeg",
        asset_dir / "greenery.jpeg",
        asset_dir / "lalbagh.jpeg",
    ]
    captions = [
        ("Tree-lined Bengaluru", "Clean, shaded streets make everyday travel healthier and calmer. Protecting roadside greenery begins with keeping litter away from tree roots, drains, and footpaths."),
        ("A city of colour", "Bengaluru's flowering avenues show how beauty and civic care belong together. Responsible disposal helps these public spaces stay welcoming through every season."),
        ("Cubbon Park", "Parks are shared breathing spaces for the city. Clean paths, lawns, and tree cover give residents room to walk, rest, and reconnect with nature."),
        ("Quiet green corners", "Small clean spaces matter too. When streets and neighbourhood edges are cared for, Bengaluru's natural character becomes part of daily life."),
        ("Lalbagh in the morning", "Lalbagh reminds us that a clean city is also a resilient city. Reducing waste protects soil, water, wildlife, and the people who enjoy these gardens."),
    ]
    photos = []
    for image_path in image_files:
        try:
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            photos.append(f"data:image/jpeg;base64,{encoded}")
        except OSError:
            continue
    if not photos:
        return
    cards = []
    for photo, (title, caption) in zip(photos, captions):
        cards.append(
            f'<article class="story-card" data-story-text="{html.escape(caption)}" style="background-image:url(\'{photo}\')">'
            f'<div class="story-card-shade"></div><div class="story-card-content">'
            f'<div class="story-card-kicker">BENGALURU · CLEAN CITY</div><h3>{html.escape(title)}</h3>'
            f'<p class="story-card-text" aria-live="polite"></p></div></article>'
        )
    card_markup = "".join(cards)
    story_html = f"""
    <section class="bengaluru-story" aria-label="Bengaluru greenery and clean-city story">
      <div class="story-copy">
        <div class="story-kicker">BENGALURU · THE GARDEN CITY</div>
        <h2>Where the city breathes</h2>
        <p>Bengaluru's greenery is part of its identity — and keeping it clean is a shared responsibility. Scroll through the city's green spaces and see why every responsible report and cleanup helps protect its character.</p>
      </div>
      <div class="story-gallery" tabindex="0" aria-label="Scroll down to discover Bengaluru greenery">{card_markup}</div>
    </section>
    <style>
      .bengaluru-story{{position:relative;margin:34px 0 10px;overflow:visible;background:transparent;color:#f3f7ed;padding:12px 0 0}}
      .story-copy{{position:relative;max-width:820px;padding:0 48px 30px}}
      .story-kicker{{color:#b8ef57;font-size:.72rem;font-weight:800;letter-spacing:.16em;margin-bottom:10px}}
      .story-copy h2{{font-size:clamp(1.55rem,3vw,2.25rem);margin:0 0 14px;color:#f3f7ed;letter-spacing:-.03em}}
      .story-copy p{{font-size:1.05rem;line-height:1.75;color:#d0ddcc;margin:0}}
      .story-gallery{{display:flex;flex-direction:column;gap:34px;overflow:visible;padding:0 48px;scroll-behavior:smooth;outline:none}}
      .story-card{{position:relative;flex:0 0 420px;overflow:hidden;background-position:center;background-size:cover;border:0;border-radius:18px;isolation:isolate;opacity:.48;transform:scale(.84);transform-origin:center;transition:transform .7s ease,opacity .7s ease,filter .7s ease;filter:saturate(.72) brightness(.78)}}
      .story-card.is-active{{opacity:.9;transform:scale(1);filter:saturate(.92) brightness(.96);box-shadow:0 16px 34px rgba(0,0,0,.24)}}
      .story-card-shade{{position:absolute;inset:0;background:linear-gradient(180deg,rgba(5,20,12,.08),rgba(5,20,12,.86));z-index:-1}}
      .story-card-content{{position:absolute;inset:auto 20px 18px;color:#f3f7ed}}
      .story-card-kicker{{color:#b8ef57;font-size:.62rem;font-weight:800;letter-spacing:.12em;margin-bottom:6px}}
      .story-card h3{{font-size:1.25rem;margin:0 0 7px;color:#fff}}
      .story-card-text{{font-size:.9rem;line-height:1.45;color:#e1ebde;margin:0;min-height:58px}}
      .story-scroll-hint{{padding:24px 48px 6px;color:#b8ef57;font-size:1.35rem;font-weight:800;text-align:center;letter-spacing:.02em}}
      @media (max-width:700px){{.story-copy{{padding:0 26px 22px}}.story-copy p{{font-size:.98rem;line-height:1.65}}.story-gallery{{padding-left:26px;padding-right:26px;gap:26px}}.story-card{{flex-basis:360px}}.story-scroll-hint{{padding:0 26px}}}}
    </style>
    <script>
      (() => {{
        const cards = document.querySelectorAll('.story-card');
        const typeCard = (card) => {{
          card.classList.add('is-active');
          if (card.dataset.played === '1') return;
          card.dataset.played = '1';
          const target = card.querySelector('.story-card-text');
          const text = card.dataset.storyText || '';
          let index = 0;
          const tick = () => {{
            target.textContent = text.slice(0, index++);
            if (index <= text.length) window.setTimeout(tick, 20);
          }};
          tick();
        }};
        if ('IntersectionObserver' in window) {{
          const observer = new IntersectionObserver((entries) => {{
            entries.forEach(entry => {{
              if (entry.isIntersecting) typeCard(entry.target);
              else entry.target.classList.remove('is-active');
            }});
          }}, {{threshold: .58}});
          cards.forEach(card => observer.observe(card));
        }} else {{ cards.forEach(typeCard); }}
      }})();
    </script>
    """
    components.html(story_html, height=2500, scrolling=False)


def landing_page():
    st.title("Swachh Track: AI-Powered Roadside Waste Detection and Civic Response")
    st.subheader("Bengaluru waste intelligence and civic response")
    st.write("Choose the portal that matches your role. Each portal has its own login and protected workspace.")
    st.markdown('<div id="login-portals"></div>', unsafe_allow_html=True)
    cards = st.columns(4)
    for column, (role, (label, description, route)) in zip(cards, ROLE_INFO.items()):
        with column:
            st.markdown(f"### {label}")
            st.caption(description)
            if st.button(f"Open {label}", key=f"home_{role}", use_container_width=True):
                go(f"{role}-login")
    st.divider()
    st.info("Phone live capture is opened separately on a phone connected to the laptop's Wi-Fi. It feeds the Citizen and operations workspaces through a session ID.")
    bengaluru_story()
    st.markdown('<p class="landing-login-cta"><a href="#login-portals">Login above to move further</a></p>', unsafe_allow_html=True)


def login_page(role: str):
    label, description, dashboard = ROLE_INFO[role]
    st.title(f"{label} login")
    st.caption(description)
    if st.button("← Back to EVS home", key=f"back_{role}"):
        go("home")
    left, center, right = st.columns([1, 2, 1])
    with center:
        with st.form(f"login_form_{role}"):
            email = st.text_input("Email", key=f"login_email_{role}")
            password = st.text_input("Password", type="password", key=f"login_password_{role}")
            submitted = st.form_submit_button(f"Login as {label}", type="primary", use_container_width=True)
        if submitted:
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
                new_username = st.text_input("Username (different from email)", key=f"new_username_{role}")
                new_password = st.text_input("New password", type="password", key=f"new_password_{role}")
                if st.button("Create account", key=f"create_{role}"):
                    try:
                        response = api("POST", "/auth/register", json={"email": new_email.strip(), "username": new_username.strip(), "password": new_password, "role": role})
                        response.raise_for_status()
                        st.success("Account created. Login above.")
                    except Exception as exc:
                        st.error(f"Could not create account: {error_text(exc)}")


def authenticated_nav(user: dict):
    with st.sidebar:
        st.markdown("### Bengaluru Waste Intelligence & Civic Response")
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
    try:
        payload = api("GET", "/me/profile", token).json()
        profile = payload.get("profile") or {}
        badges = payload.get("badges", [])
        certificates = payload.get("certificates", [])
        edit_key = f"profile_edit_{user['id']}"
        editing = st.session_state.get(edit_key, False)
        display_name = profile.get("display_name") or user.get("email", "User").split("@")[0]
        username = profile.get("username") or display_name.lower().replace(" ", "_")
        initials = "".join(part[0] for part in display_name.split()[:2]).upper() or "EVS"
        photo_url = profile.get("photo_url")
        st.markdown('<div class="evs-kicker">Community profile</div>', unsafe_allow_html=True)
        st.markdown('<div class="evs-profile">', unsafe_allow_html=True)
        photo_col, info_col = st.columns([1, 4])
        with photo_col:
            if photo_url:
                try:
                    image_response = api("GET", photo_url)
                    if image_response.ok:
                        st.image(image_response.content, width=112)
                    else:
                        st.markdown(f'<div class="evs-avatar">{html.escape(initials)}</div>', unsafe_allow_html=True)
                except Exception:
                    st.markdown(f'<div class="evs-avatar">{html.escape(initials)}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="evs-avatar">{html.escape(initials)}</div>', unsafe_allow_html=True)
        with info_col:
            st.markdown(f'<div class="evs-handle">@{html.escape(username)}</div><div class="evs-name">{html.escape(display_name)} · {html.escape(user.get("role", "member"))}</div>', unsafe_allow_html=True)
            st.markdown(f'<span class="evs-stat"><b>{len(certificates)}</b>certificates</span><span class="evs-stat"><b>{len(badges)}</b>badges</span><span class="evs-stat"><b>{"Verified" if profile.get("verified") else "Member"}</b>status</span>', unsafe_allow_html=True)
            if profile.get("bio"):
                st.markdown(f'<div class="evs-bio">{html.escape(profile["bio"])}</div>', unsafe_allow_html=True)
            if profile.get("organization"):
                st.markdown(f'<span class="evs-chip">{html.escape(profile["organization"])}</span>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        edit_col, _ = st.columns([1, 4])
        with edit_col:
            if st.button("Close editor" if editing else "Edit profile", key=f"toggle_{user['id']}"):
                st.session_state[edit_key] = not editing
                st.rerun()
        if editing:
            with st.form(f"profile_form_{user['id']}"):
                form_display_name = st.text_input("Display name", value=display_name)
                form_username = st.text_input("Username", value=username, help="This is public and different from your email.")
                form_bio = st.text_area("Bio", value=profile.get("bio", ""), height=100)
                form_org = st.text_input("Organization / department", value=profile.get("organization") or "")
                form_discoverable = st.checkbox("Appear in verified community search", value=bool(profile.get("discoverable")))
                photo = st.file_uploader("Upload profile photo", type=["jpg", "jpeg", "png"], key=f"profile_photo_{user['id']}")
                save = st.form_submit_button("Save changes", type="primary")
            if save:
                try:
                    response = api("PATCH", "/me/profile", token, json={"display_name": form_display_name.strip(), "username": form_username.strip(), "bio": form_bio.strip(), "organization": form_org.strip(), "discoverable": form_discoverable})
                    response.raise_for_status()
                    if photo is not None:
                        photo_response = api("POST", "/me/profile/photo", token, files={"photo": (photo.name, photo.getvalue(), photo.type)})
                        photo_response.raise_for_status()
                    st.session_state[edit_key] = False
                    st.success("Profile saved to the database.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save profile: {error_text(exc)}")
        if badges:
            st.markdown("#### Badges earned", unsafe_allow_html=True)
            st.markdown("".join(f'<span class="evs-chip">🏅 {html.escape(item.get("badge_name", "Civic badge"))}</span>' for item in badges), unsafe_allow_html=True)
        if certificates:
            st.markdown("#### Completion certificates", unsafe_allow_html=True)
            for certificate in certificates:
                st.markdown(f'<div class="evs-cert"><b>Certificate {html.escape(certificate.get("certificate_no", "EVS certificate"))}</b><br><small>Issued for Incident #{certificate.get("incident_id", "—")} · {html.escape(certificate.get("created_at", ""))}</small></div>', unsafe_allow_html=True)
        notifications = api("GET", "/notifications", token).json().get("notifications", [])
        if notifications:
            with st.expander(f"Notifications ({len(notifications)})"):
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
        st.title("Bengaluru Waste Intelligence & Civic Response")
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
