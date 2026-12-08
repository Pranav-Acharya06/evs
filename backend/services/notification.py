from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage

import requests


class NotificationService:
    """Always records in-app dispatches; external channels are opt-in."""
    def __init__(self, store):
        self.store = store

    def dispatch(self, incident: dict, *, email: str | None = None, telegram_chat_id: str | None = None):
        self.store.add_alert(incident["id"], "in_app", "dispatch_board")
        if email and os.getenv("EVS_SMTP_HOST"):
            message = EmailMessage()
            message["Subject"] = f"EVS incident #{incident['id']}"
            message["From"] = os.getenv("EVS_SMTP_FROM", "evs@localhost")
            message["To"] = email
            message.set_content(f"CRI {incident['cri']} ({incident['cri_band']}); ward {incident.get('ward_id') or 'unassigned'}.")
            with smtplib.SMTP(os.environ["EVS_SMTP_HOST"], int(os.getenv("EVS_SMTP_PORT", "587")), timeout=10) as smtp:
                smtp.starttls()
                smtp.login(os.environ["EVS_SMTP_USER"], os.environ["EVS_SMTP_PASSWORD"])
                smtp.send_message(message)
            self.store.add_alert(incident["id"], "email", email)
        if telegram_chat_id and os.getenv("EVS_TELEGRAM_BOT_TOKEN"):
            self._telegram(telegram_chat_id, incident)
            self.store.add_alert(incident["id"], "telegram", telegram_chat_id)

    def _telegram(self, chat_id, incident):
        token = os.environ["EVS_TELEGRAM_BOT_TOKEN"]
        base = f"https://api.telegram.org/bot{token}"
        text = f"EVS alert #{incident['id']}\nCRI: {incident['cri']} ({incident['cri_band']})\nWard: {incident.get('ward_id') or 'unassigned'}"
        response = requests.post(f"{base}/sendMessage", data={"chat_id": chat_id, "text": text}, timeout=10)
        response.raise_for_status()
        if incident.get("latitude") is not None and incident.get("longitude") is not None:
            response = requests.post(f"{base}/sendLocation", data={"chat_id": chat_id, "latitude": incident["latitude"], "longitude": incident["longitude"]}, timeout=10)
            response.raise_for_status()
        image_path = incident.get("image_path")
        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as photo:
                response = requests.post(f"{base}/sendPhoto", data={"chat_id": chat_id, "caption": text}, files={"photo": photo}, timeout=20)
                response.raise_for_status()
