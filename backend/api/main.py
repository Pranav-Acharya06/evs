from __future__ import annotations

from typing import Dict

from fastapi import FastAPI
from pydantic import BaseModel

from backend.services.waste_service import WasteService

app = FastAPI(title="EVS Waste Intelligence API", version="0.1.0")
service = WasteService()

NAV_ITEMS = [
    {"id": "overview", "label": "Overview"},
    {"id": "monitoring", "label": "Monitoring"},
    {"id": "impact", "label": "Impact"},
    {"id": "pipeline", "label": "Pipeline"},
]

WORKSPACES = [
    {"id": "evs", "label": "EVS Analysis"},
    {"id": "ngo", "label": "NGO Workspace"},
    {"id": "bbmp", "label": "BBMP Workspace"},
]


class AnalyzeRequest(BaseModel):
    item_counts: Dict[str, int]
    segment_length_m: float = 100.0
    strip_width_m: float = 2.0


@app.get("/")
def root() -> dict:
    return {
        "service": "evs-waste-intelligence",
        "status": "ok",
        "pipeline": "front-end -> api -> ai-interface -> spatial-db",
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "evs-waste-intelligence"}


@app.post("/analyze")
def analyze(request: AnalyzeRequest) -> dict:
    if not request.item_counts:
        return {
            "total_items": 0,
            "area_m2": 0.0,
            "categories": [],
        }

    summary = service.analyze_segment(
        request.item_counts,
        segment_length_m=request.segment_length_m,
        strip_width_m=request.strip_width_m,
    )

    return {
        "total_items": summary.total_items,
        "area_m2": summary.area_m2,
        "categories": [
            {
                "waste_type": waste_type.value,
                "count": score.count,
                "share_percent": score.share_percent,
                "priority_score": score.priority_score,
                "criticality": score.criticality,
                "gdi": score.gdi,
            }
            for waste_type, score in summary.category_breakdown.items()
        ],
    }


@app.get("/summary")
def summary() -> dict:
    return {
        "message": "Waste summary endpoint ready for dashboard integration.",
        "status": "ready",
    }


@app.get("/navigation")
def navigation() -> dict:
    return {
        "views": NAV_ITEMS,
        "workspaces": WORKSPACES,
    }
