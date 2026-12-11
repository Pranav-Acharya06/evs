from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


class CivicStore:
    def __init__(self, path: str | Path = "data/evs.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self):
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init(self):
        try:
            with self._connect() as db:
                db.executescript("""
            CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, role TEXT NOT NULL, ward_id TEXT, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS incidents (id INTEGER PRIMARY KEY, reporter_id INTEGER NOT NULL, latitude REAL, longitude REAL, ward_id TEXT, gdi REAL NOT NULL, cri REAL NOT NULL, cri_band TEXT NOT NULL, status TEXT NOT NULL, image_path TEXT, created_at TEXT NOT NULL, resolved_at TEXT, image_deleted_at TEXT, baseline_count INTEGER);
            CREATE TABLE IF NOT EXISTS citizen_reports (id INTEGER PRIMARY KEY, incident_id INTEGER NOT NULL, reporter_id INTEGER NOT NULL, source TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY, incident_id INTEGER NOT NULL, channel TEXT NOT NULL, recipient TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS incident_assignments (id INTEGER PRIMARY KEY, incident_id INTEGER NOT NULL, assignee TEXT NOT NULL, assigned_by INTEGER, worker_id INTEGER, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS user_profiles (user_id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, display_name TEXT NOT NULL, bio TEXT NOT NULL DEFAULT '', photo_path TEXT, organization TEXT, discoverable INTEGER NOT NULL DEFAULT 0, verified INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS certificates (id INTEGER PRIMARY KEY, worker_id INTEGER NOT NULL, incident_id INTEGER NOT NULL, certificate_no TEXT UNIQUE NOT NULL, qr_token TEXT UNIQUE NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS badges (id INTEGER PRIMARY KEY, worker_id INTEGER NOT NULL, badge_code TEXT NOT NULL, badge_name TEXT NOT NULL, awarded_at TEXT NOT NULL, UNIQUE(worker_id,badge_code));
            CREATE TABLE IF NOT EXISTS notifications (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, incident_id INTEGER, kind TEXT NOT NULL, title TEXT NOT NULL, message TEXT NOT NULL, is_read INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, sender_id INTEGER NOT NULL, recipient_id INTEGER NOT NULL, incident_id INTEGER, body TEXT NOT NULL, created_at TEXT NOT NULL, read_at TEXT);
            CREATE TABLE IF NOT EXISTS cleanup_verifications (id INTEGER PRIMARY KEY, incident_id INTEGER NOT NULL, officer_id INTEGER NOT NULL, latitude REAL, longitude REAL, drop_percent REAL NOT NULL, verified INTEGER NOT NULL, after_image_path TEXT, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS cleanup_submissions (id INTEGER PRIMARY KEY, incident_id INTEGER NOT NULL, worker_id INTEGER NOT NULL, latitude REAL, longitude REAL, distance_m REAL, similarity REAL, before_count INTEGER, after_count INTEGER, drop_percent REAL, outcome TEXT NOT NULL, after_image_path TEXT, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS closeout_sessions (token TEXT PRIMARY KEY, incident_id INTEGER NOT NULL, worker_id INTEGER NOT NULL, expires_at TEXT NOT NULL, used_at TEXT);
            """)
                self._ensure_column(db, "incidents", "resolved_at", "TEXT")
                self._ensure_column(db, "incidents", "image_deleted_at", "TEXT")
                self._ensure_column(db, "incidents", "baseline_count", "INTEGER")
                self._ensure_column(db, "incident_assignments", "worker_id", "INTEGER")
        except sqlite3.DatabaseError as exc:
            raise RuntimeError(f"SQLite database is not readable: {self.path}. Back it up and recreate it. ({exc})") from exc

    @staticmethod
    def _ensure_column(db, table: str, column: str, definition: str):
        columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    @staticmethod
    def _hash(password: str, salt: bytes | None = None):
        salt = salt or secrets.token_bytes(16)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 120_000)
        return salt.hex() + ":" + digest.hex()

    @classmethod
    def _check(cls, password: str, stored: str):
        salt, _ = stored.split(":", 1)
        return secrets.compare_digest(cls._hash(password, bytes.fromhex(salt)), stored)

    def create_user(self, email: str, password: str, role: str, ward_id: str | None = None, username: str | None = None):
        if role not in {"citizen", "bbmp_officer", "volunteer", "bbmp_worker"}:
            raise ValueError("invalid role")
        with self._connect() as db:
            cur = db.execute("INSERT INTO users(email,password_hash,role,ward_id,created_at) VALUES(?,?,?,?,?)", (email.lower(), self._hash(password), role, ward_id, _now()))
            user = {"id": cur.lastrowid, "email": email.lower(), "role": role, "ward_id": ward_id}
        chosen_username = (username or email.split("@")[0]).strip().lstrip("@").lower()
        self.create_profile(user["id"], chosen_username, email.split("@")[0], "", None, None, role in {"volunteer", "bbmp_worker"}, role in {"volunteer", "bbmp_worker"})
        return user

    def get_user_by_email(self, email: str):
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE email=?", (email.lower(),)).fetchone()
            return dict(row) if row else None

    def ensure_demo_workers(self):
        workers = []
        for index in range(1, 4):
            email = f"bbmp.worker{index}@evs.local"
            password = os.getenv(f"EVS_BBMP_WORKER{index}_PASSWORD")
            user = self.get_user_by_email(email)
            if not user:
                if not password:
                    continue
                user = self.create_user(email, password, "bbmp_worker")
            workers.append(user)
        return workers

    def authenticate(self, email: str, password: str):
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE email=?", (email.lower(),)).fetchone()
        if not row or not self._check(password, row["password_hash"]):
            return None
        return dict(row)

    def ensure_demo_user(self):
        email = "demo-phone@evs.local"
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if row:
            return dict(row)
        return self.create_user(email, "demo-only-local", "citizen")

    def create_incident(self, data: dict):
        with self._connect() as db:
            cur = db.execute("INSERT INTO incidents(reporter_id,latitude,longitude,ward_id,gdi,cri,cri_band,status,image_path,created_at,baseline_count) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (data["reporter_id"], data.get("latitude"), data.get("longitude"), data.get("ward_id"), data.get("gdi", 0), data.get("cri", 0), data.get("cri_band", "Low"), "Open", data.get("image_path"), _now(), data.get("baseline_count")))
            incident_id = cur.lastrowid
        return self.get_incident(incident_id)

    def get_incident(self, incident_id: int):
        with self._connect() as db:
            row = db.execute("SELECT * FROM incidents WHERE id=?", (incident_id,)).fetchone()
            return dict(row) if row else None

    def list_incidents(self, ward_id: str | None = None, reporter_id: int | None = None):
        with self._connect() as db:
            rows = db.execute("SELECT * FROM incidents WHERE (? IS NULL OR ward_id=?) AND (? IS NULL OR reporter_id=?)", (ward_id, ward_id, reporter_id, reporter_id)).fetchall()
            incidents = [dict(row) for row in rows]
        band_rank = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
        status_rank = {"Open": 0, "Assigned": 1, "Resolved": 2}
        incidents.sort(key=lambda row: (status_rank.get(row.get("status"), 9), band_rank.get(row.get("cri_band"), 9), -(row.get("cri") or 0), row.get("created_at") or ""))
        for index, row in enumerate(incidents, 1):
            row["priority_rank"] = index
        return incidents

    def update_status(self, incident_id: int, status: str):
        if status not in {"Open", "Assigned", "Resolved"}:
            raise ValueError("invalid status")
        with self._connect() as db:
            resolved_at = _now() if status == "Resolved" else None
            db.execute("UPDATE incidents SET status=?, resolved_at=? WHERE id=?", (status, resolved_at, incident_id))
        return self.get_incident(incident_id)

    def update_incident_metrics(self, incident_id: int, data: dict):
        with self._connect() as db:
            db.execute("UPDATE incidents SET latitude=?,longitude=?,ward_id=?,gdi=?,cri=?,cri_band=?,image_path=?,baseline_count=? WHERE id=?", (data.get("latitude"), data.get("longitude"), data.get("ward_id"), data.get("gdi", 0), data.get("cri", 0), data.get("cri_band", "Low"), data.get("image_path"), data.get("baseline_count"), incident_id))
        return self.get_incident(incident_id)

    def add_alert(self, incident_id: int, channel: str, recipient: str | None = None):
        with self._connect() as db:
            db.execute("INSERT INTO alerts(incident_id,channel,recipient,status,created_at) VALUES(?,?,?,?,?)", (incident_id, channel, recipient, "queued", _now()))

    def add_assignment(self, incident_id: int, assignee: str, assigned_by: int | None = None):
        worker = self.get_user_by_email(assignee)
        with self._connect() as db:
            cur = db.execute("INSERT INTO incident_assignments(incident_id,assignee,assigned_by,worker_id,created_at) VALUES(?,?,?,?,?)", (incident_id, assignee, assigned_by, worker["id"] if worker else None, _now()))
            return {"id": cur.lastrowid, "incident_id": incident_id, "assignee": assignee, "assigned_by": assigned_by, "worker_id": worker["id"] if worker else None}

    def list_assignments(self, incident_id: int):
        with self._connect() as db:
            rows = db.execute("SELECT * FROM incident_assignments WHERE incident_id=? ORDER BY created_at", (incident_id,)).fetchall()
            return [dict(row) for row in rows]

    def list_users_by_role(self, role: str):
        with self._connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM users WHERE role=? ORDER BY id", (role,)).fetchall()]

    def create_closeout_session(self, incident_id: int, worker_id: int, ttl_minutes: int = 15):
        token = secrets.token_urlsafe(32)
        expires = datetime.now(timezone.utc) + timedelta(minutes=ttl_minutes)
        with self._connect() as db:
            db.execute("INSERT INTO closeout_sessions(token,incident_id,worker_id,expires_at) VALUES(?,?,?,?)", (token, incident_id, worker_id, expires.isoformat()))
        return {"token": token, "incident_id": incident_id, "expires_at": expires.isoformat()}

    def get_closeout_session(self, token: str):
        with self._connect() as db:
            row = db.execute("SELECT * FROM closeout_sessions WHERE token=?", (token,)).fetchone()
            return dict(row) if row else None

    def record_closeout(self, data: dict):
        with self._connect() as db:
            cur = db.execute("INSERT INTO cleanup_submissions(incident_id,worker_id,latitude,longitude,distance_m,similarity,before_count,after_count,drop_percent,outcome,after_image_path,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (data["incident_id"], data["worker_id"], data.get("latitude"), data.get("longitude"), data.get("distance_m"), data.get("similarity"), data.get("before_count"), data.get("after_count"), data.get("drop_percent"), data["outcome"], data.get("after_image_path"), _now()))
            return {"id": cur.lastrowid, **data}

    def create_profile(self, user_id: int, username: str, display_name: str, bio: str = "", photo_path: str | None = None, organization: str | None = None, discoverable: bool = False, verified: bool = False):
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO user_profiles(user_id,username,display_name,bio,photo_path,organization,discoverable,verified,created_at) VALUES(?,?,?,?,?,?,?,?,?)", (user_id, username.lower(), display_name, bio, photo_path, organization, int(discoverable), int(verified), _now()))
            return self.get_profile(user_id)

    def get_profile(self, user_id: int):
        with self._connect() as db:
            row = db.execute("SELECT * FROM user_profiles WHERE user_id=?", (user_id,)).fetchone()
            return dict(row) if row else None

    def search_profiles(self, query: str):
        query = f"%{query.lower()}%"
        with self._connect() as db:
            rows = db.execute("SELECT * FROM user_profiles WHERE discoverable=1 AND (lower(username) LIKE ? OR lower(display_name) LIKE ? OR lower(COALESCE(organization,'')) LIKE ?) LIMIT 25", (query, query, query)).fetchall()
            return [dict(row) for row in rows]

    def update_profile(self, user_id: int, payload: dict):
        current = self.get_profile(user_id)
        if not current:
            user = self.get_user(user_id)
            current = self.create_profile(user_id, user["email"].split("@")[0], user["email"].split("@")[0])
        allowed = {"username", "display_name", "bio", "photo_path", "organization", "discoverable"}
        values = {key: payload[key] for key in allowed if key in payload}
        if not values:
            return current
        assignments = ",".join(f"{key}=?" for key in values)
        params = list(values.values()) + [user_id]
        with self._connect() as db:
            db.execute(f"UPDATE user_profiles SET {assignments} WHERE user_id=?", params)
        return self.get_profile(user_id)

    def get_user(self, user_id: int):
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
            return dict(row) if row else None

    def list_certificates(self, worker_id: int):
        with self._connect() as db:
            rows = db.execute("SELECT * FROM certificates WHERE worker_id=? ORDER BY created_at DESC", (worker_id,)).fetchall()
            return [dict(row) for row in rows]

    def get_certificate(self, qr_token: str):
        with self._connect() as db:
            row = db.execute("SELECT * FROM certificates WHERE qr_token=?", (qr_token,)).fetchone()
            return dict(row) if row else None

    def list_badges(self, worker_id: int):
        with self._connect() as db:
            rows = db.execute("SELECT * FROM badges WHERE worker_id=? ORDER BY awarded_at DESC", (worker_id,)).fetchall()
            return [dict(row) for row in rows]

    def add_notification(self, user_id: int, kind: str, title: str, message: str, incident_id: int | None = None):
        with self._connect() as db:
            cur = db.execute("INSERT INTO notifications(user_id,incident_id,kind,title,message,created_at) VALUES(?,?,?,?,?,?)", (user_id, incident_id, kind, title, message, _now()))
            return cur.lastrowid

    def list_notifications(self, user_id: int):
        with self._connect() as db:
            rows = db.execute("SELECT * FROM notifications WHERE user_id=? ORDER BY created_at DESC LIMIT 100", (user_id,)).fetchall()
            return [dict(row) for row in rows]

    def send_message(self, sender_id: int, recipient_id: int, body: str, incident_id: int | None = None):
        with self._connect() as db:
            cur = db.execute("INSERT INTO messages(sender_id,recipient_id,incident_id,body,created_at) VALUES(?,?,?,?,?)", (sender_id, recipient_id, incident_id, body, _now()))
            message = {"id": cur.lastrowid, "sender_id": sender_id, "recipient_id": recipient_id, "incident_id": incident_id, "body": body}
        self.add_notification(recipient_id, "message", "New message", body[:120], incident_id)
        return message

    def award_completion(self, incident_id: int):
        workers = [row["worker_id"] for row in self.list_assignments(incident_id) if row.get("worker_id")]
        awards = []
        for worker_id in set(workers):
            with self._connect() as db:
                count = db.execute("SELECT COUNT(*) FROM certificates WHERE worker_id=?", (worker_id,)).fetchone()[0] + 1
                certificate_no = f"EVS-{datetime.now(timezone.utc).year}-{incident_id}-{worker_id}"
                db.execute("INSERT OR IGNORE INTO certificates(worker_id,incident_id,certificate_no,qr_token,created_at) VALUES(?,?,?,?,?)", (worker_id, incident_id, certificate_no, secrets.token_urlsafe(18), _now()))
                thresholds = [(1, "first-response", "First Response"), (5, "community-helper", "Community Helper"), (10, "civic-volunteer", "Civic Volunteer"), (25, "bengaluru-steward", "Bengaluru Steward")]
                for threshold, code, name in thresholds:
                    if count >= threshold:
                        db.execute("INSERT OR IGNORE INTO badges(worker_id,badge_code,badge_name,awarded_at) VALUES(?,?,?,?)", (worker_id, code, name, _now()))
            self.add_notification(worker_id, "certificate", "Completion certificate issued", f"Incident #{incident_id} was resolved by BBMP.", incident_id)
            awards.append({"worker_id": worker_id, "completed_tasks": count})
        return awards

    def cleanup_resolved_images(self, upload_root: str | Path, retention_days: int = 5):
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        cleaned = []
        root = Path(upload_root).resolve()
        with self._connect() as db:
            rows = db.execute("SELECT id,image_path,resolved_at FROM incidents WHERE status='Resolved' AND image_path IS NOT NULL AND resolved_at IS NOT NULL AND image_deleted_at IS NULL").fetchall()
            for row in rows:
                try:
                    resolved = datetime.fromisoformat(row["resolved_at"])
                    image = Path(row["image_path"]).resolve()
                    if resolved < cutoff and image.parent == root:
                        image.unlink(missing_ok=True)
                        db.execute("UPDATE incidents SET image_path=NULL,image_deleted_at=? WHERE id=?", (_now(), row["id"]))
                        cleaned.append(row["id"])
                except (OSError, ValueError):
                    continue
        return cleaned


def _now():
    return datetime.now(timezone.utc).isoformat()
