from pathlib import Path

from backend.db.store import CivicStore
from backend.services.civic_service import distance_m, verify_cleanup
from src.cri_calculator import calculate_cri


def test_cri_marks_hazardous_as_critical():
    result = calculate_cri({"medical_waste": 1}, 200)
    assert result.band == "Critical"
    assert result.hazardous_present is True
    assert result.non_degradable_count == 1


def test_cleanup_requires_50m_and_80_percent_drop():
    before = {"latitude": 12.9716, "longitude": 77.5946, "item_count": 10}
    after = {"latitude": 12.97165, "longitude": 77.59465, "item_count": 1}
    result = verify_cleanup(before, after)
    assert result["verified"] is True
    assert result["drop_percent"] == 90.0


def test_store_auth_and_incident(tmp_path: Path):
    store = CivicStore(tmp_path / "evs.sqlite3")
    user = store.create_user("citizen@example.test", "secret", "citizen")
    assert store.authenticate("citizen@example.test", "secret")["id"] == user["id"]
    assert store.authenticate("citizen@example.test", "wrong") is None
    incident = store.create_incident({"reporter_id": user["id"], "gdi": 8, "cri": 4, "cri_band": "Medium"})
    assert incident["status"] == "Open"
