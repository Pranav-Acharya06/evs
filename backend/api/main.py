from __future__ import annotations

import json
import os
import base64
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import requests
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.services.waste_service import WasteService
from backend.db.store import CivicStore
from backend.services.civic_service import compare_cleanup_images, distance_m, find_nearby, route_ward, verify_cleanup
from backend.services.notification import NotificationService
from src.cri_calculator import calculate_cri
from src.gps_processor import extract_exif_gps
from src.video_processor import blur_faces_and_plates
from src.detector import Detector
from src.config_loader import load_config

app = FastAPI(title="EVS Waste Intelligence API", version="0.1.0")
service = WasteService()
detector = None
store = CivicStore()
notifications = NotificationService(store)
sessions: dict[str, dict] = {}
demo_sessions: dict[str, int] = {}
demo_latest: dict[str, dict] = {}
demo_completed_sessions: set[str] = set()
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROFILE_DIR = Path("data/profiles")
PROFILE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media/profiles", StaticFiles(directory=str(PROFILE_DIR)), name="profile-media")
RETENTION_DAYS = int(os.getenv("EVS_RESOLVED_IMAGE_RETENTION_DAYS", "5"))
store.ensure_demo_workers()
store.cleanup_resolved_images(UPLOAD_DIR, RETENTION_DAYS)
try:
    detector = Detector(load_config().detector, garbage_only=False)
except Exception:
    # Keep the API available for login, uploads, GPS, and manual fallback if
    # the optional local model cannot be loaded during startup.
    detector = None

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


class LoginRequest(BaseModel):
    email: str
    password: str


class RegisterRequest(LoginRequest):
    role: str = "citizen"
    ward_id: str | None = None
    username: str | None = None


class VerifyRequest(BaseModel):
    after_latitude: float | None = None
    after_longitude: float | None = None
    before_item_count: int = Field(ge=0)
    after_item_count: int = Field(ge=0)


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


@app.get("/mobile", response_class=HTMLResponse)
def mobile_capture():
    """LAN demo page for a phone camera + GPS capture workflow."""
    return """<!doctype html><html><head><meta name='viewport' content='width=device-width,initial-scale=1'><title>EVS Mobile Capture</title>
    <style>body{font-family:system-ui;margin:0;background:#092014;color:#f3f7ed;padding:18px}button{padding:13px 18px;border:0;border-radius:10px;background:#b8ef57;font-weight:700;margin:6px 0}button:disabled{opacity:.45}video,canvas,img{width:100%;border-radius:12px;background:#152c1d}#annotated{display:block;border:3px solid #b8ef57;box-sizing:border-box;min-height:120px}input{padding:12px;width:100%;box-sizing:border-box;margin:5px 0;border-radius:8px;border:1px solid #496b50;background:#102719;color:white}.card{max-width:560px;margin:auto}.muted{color:#b7c8b2}.ok{color:#b8ef57}.success{position:fixed;inset:0;z-index:20;background:#092014;display:flex;align-items:center;justify-content:center;text-align:center;padding:20px;overflow:auto}.success[hidden]{display:none}.success>div{width:min(680px,100%);text-align:left}.success h1,.success .success-lead{text-align:center}.success-lead{color:#b8ef57;font-weight:700}.report-card{background:#102719;border:1px solid #496b50;border-radius:16px;padding:14px;margin:18px 0}.report-table{width:100%;border-collapse:collapse;font-size:.95rem}.report-table th,.report-table td{padding:11px 8px;border-bottom:1px solid #315238;text-align:left;vertical-align:top;overflow-wrap:anywhere}.report-table th{color:#b8ef57;font-weight:700}.report-table tr:last-child td{border-bottom:0}.report-table td:first-child{color:#b7c8b2;width:42%}.status-pill{display:inline-block;background:#b8ef57;color:#092014;border-radius:999px;padding:4px 10px;font-weight:700}</style></head>
    <body><div id='successOverlay' class='success' hidden><div><h1>✅ Image uploaded successfully</h1><p class='success-lead'>Incident submitted to the civic dispatch database</p><div id='successSummary' class='report-card'></div><button id='sendAgain'>Send again</button></div></div><div class='card'><h1>EVS Mobile Civic Capture</h1><p class='muted'>Preview frames are analyzed live. Only the frame you capture is uploaded as the civic incident.</p>
    <button id='start'>Start camera + live GPS</button><button id='captureDetected' disabled>Capture &amp; send detected frame</button><video id='video' autoplay playsinline></video><canvas id='canvas' hidden></canvas><canvas id='annotated'></canvas>
    <hr><p class='muted'>HTTP fallback: capture one photo with the phone camera.</p><input id='fallback' type='file' accept='image/*' capture='environment'><button id='sendFallback'>Send captured photo</button>
    <label>Address / landmark (select a suggestion to set coordinates)</label><input id='address' list='suggestions' placeholder='e.g. Nagenahalli, Bengaluru'><datalist id='suggestions'></datalist>
    <p id='gps' class='muted'>GPS: waiting for permission</p><p class='muted'>Session ID: <code id='session'></code></p><p id='uploadStatus' class='ok'>No upload yet.</p><p id='result' class='ok'></p><p class='muted'>Continuous mode requires HTTPS on most phones. The fallback above works over this HTTP address.</p>
    <input id='manualLat' type='number' step='0.000001' placeholder='Manual latitude'><input id='manualLon' type='number' step='0.000001' placeholder='Manual longitude'>
    <script>
    const sessionId=window.crypto?.randomUUID?.()||('phone-'+Date.now()+'-'+Math.random().toString(36).slice(2)); document.getElementById('session').textContent=sessionId; let stream,lat=null,lon=null,lastAddress=''; let places=[];
    const gps=document.getElementById('gps'), result=document.getElementById('result'), uploadStatus=document.getElementById('uploadStatus'); let gpsReady=false;
    const address=document.getElementById('address');
    let searchTimer; address.addEventListener('input',()=>{clearTimeout(searchTimer); searchTimer=setTimeout(async()=>{if(address.value.trim().length<3)return; try{const response=await fetch('/geocode/search?q='+encodeURIComponent(address.value)); places=await response.json(); document.getElementById('suggestions').innerHTML=places.map(p=>`<option value="${p.display_name.replaceAll('"','&quot;')}"></option>`).join('')}catch(e){}},350)}); address.addEventListener('change',()=>{const place=places.find(p=>p.display_name===address.value);if(place){lat=Number(place.latitude);lon=Number(place.longitude);gpsReady=true;lastAddress=place.display_name;gps.textContent=`Location selected: ${lat.toFixed(6)}, ${lon.toFixed(6)}`;}});
    function setPosition(pos){lat=pos.coords.latitude;lon=pos.coords.longitude;gpsReady=true;gps.textContent=`GPS: ${lat.toFixed(6)}, ${lon.toFixed(6)}`; fetch(`https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat=${lat}&lon=${lon}`,{headers:{'Accept-Language':'en'}}).then(r=>r.json()).then(x=>{lastAddress=x.display_name||''; if(lastAddress)document.getElementById('address').value=lastAddress}).catch(()=>{});}
    let lastRawBlob=null,lastDetails=[]; const sourceCanvas=document.getElementById('canvas'), annotatedCanvas=document.getElementById('annotated');
    function drawBoxes(){const ctx=annotatedCanvas.getContext('2d');annotatedCanvas.width=sourceCanvas.width;annotatedCanvas.height=sourceCanvas.height;ctx.drawImage(sourceCanvas,0,0);ctx.lineWidth=Math.max(3,sourceCanvas.width/320);ctx.font=`${Math.max(18,sourceCanvas.width/35)}px sans-serif`;lastDetails.forEach(d=>{const [x1,y1,x2,y2]=d.bbox;ctx.strokeStyle='#b8ef57';ctx.strokeRect(x1,y1,x2-x1,y2-y1);const label=`${d.class_name} ${(d.confidence*100).toFixed(0)}%`;const width=ctx.measureText(label).width;ctx.fillStyle='#b8ef57';ctx.fillRect(x1,y1-Math.max(25,sourceCanvas.width/24),width+12,Math.max(25,sourceCanvas.width/24));ctx.fillStyle='#092014';ctx.fillText(label,x1+6,y1-7);});}
    // Live previews do not create incidents. Only the explicit capture below
    // ends the session and persists one annotated image.
    let previewTimer2=null, lastPreviewData={};
    async function previewFrame2(blob){const form=new FormData();form.append('image',blob,'preview.jpg');result.textContent='Analyzing live frame…';const response=await fetch('/demo/preview',{method:'POST',body:form});const data=await response.json();if(response.ok){lastPreviewData=data;lastDetails=data.detection_details||[];if(data.annotated_image){const annotatedImage=new Image();annotatedImage.onload=()=>{annotatedCanvas.width=annotatedImage.naturalWidth;annotatedCanvas.height=annotatedImage.naturalHeight;annotatedCanvas.getContext('2d').drawImage(annotatedImage,0,0)};annotatedImage.src='data:image/jpeg;base64,'+data.annotated_image}else{drawBoxes()}document.getElementById('captureDetected').disabled=false;result.textContent=`Preview ready: ${data.detections} object(s) · GDI ${data.gdi} · CRI ${data.cri} (${data.cri_band})`}else result.textContent=data.detail||'Preview failed'}
    let previewBusy=false;
    async function previewFrameFromCamera2(){if(!stream){return}if(previewBusy){setTimeout(previewFrameFromCamera2,500);return}if(!video.videoWidth||video.readyState<2){result.textContent='Waiting for camera frame…';setTimeout(previewFrameFromCamera2,500);return}previewBusy=true;const scale=Math.min(1,960/Math.max(video.videoWidth,video.videoHeight));sourceCanvas.width=Math.max(1,Math.round(video.videoWidth*scale));sourceCanvas.height=Math.max(1,Math.round(video.videoHeight*scale));sourceCanvas.getContext('2d').drawImage(video,0,0,sourceCanvas.width,sourceCanvas.height);const blob=await new Promise(r=>sourceCanvas.toBlob(r,'image/jpeg',.78));try{await previewFrame2(blob)}catch(e){result.textContent='Live detection request failed: '+e.message}finally{previewBusy=false;setTimeout(previewFrameFromCamera2,4000)}}
    function renderSuccess(data){const esc=value=>String(value??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const summary=[['Incident',`#${esc(data.incident_id)}`],['Session',esc(sessionId)],['Status',`<span class='status-pill'>${esc(data.status||'Open')}</span>`],['GPS',`${esc(data.latitude)}, ${esc(data.longitude)}`],['Address',esc(data.address||lastAddress||'Not provided')],['GDI',esc(data.gdi)],['CRI',`${esc(data.cri)} (${esc(data.cri_band)})`],['Ward',esc(data.ward_id||'Unassigned')]];const items=(data.detection_details||[]).map(d=>`<tr><td>${esc(d.class_name)}</td><td>${(Number(d.confidence||0)*100).toFixed(1)}%</td><td>${esc(d.bbox?.map(v=>Math.round(v)).join(', ')||'—')}</td></tr>`).join('');document.getElementById('successSummary').innerHTML=`<table class='report-table'><thead><tr><th>Incident details</th><th>Value</th></tr></thead><tbody>${summary.map(([k,v])=>`<tr><td>${k}</td><td>${v}</td></tr>`).join('')}</tbody></table><h3>Detected items (${data.detections||0})</h3>${items?`<table class='report-table'><thead><tr><th>Item</th><th>Confidence</th><th>Box</th></tr></thead><tbody>${items}</tbody></table>`:'<p class="muted">No objects were detected in this capture.</p>'}`}
    async function persistCapture2(blob){const captureButton=document.getElementById('captureDetected');captureButton.disabled=true;const form=new FormData();form.append('image',blob,'captured_detected.jpg');form.append('session_id',sessionId);form.append('latitude',lat??document.getElementById('manualLat').value);form.append('longitude',lon??document.getElementById('manualLon').value);form.append('address',document.getElementById('address').value||lastAddress);form.append('preview_json',JSON.stringify(lastPreviewData));uploadStatus.textContent='Uploading final capture…';const response=await fetch('/demo/observations',{method:'POST',body:form});const data=await response.json();if(response.ok){if(previewTimer2)clearInterval(previewTimer2);if(stream)stream.getTracks().forEach(track=>track.stop());renderSuccess(data);document.getElementById('successOverlay').hidden=false}else{captureButton.disabled=false;uploadStatus.textContent='Upload failed';result.textContent=data.detail||'Capture failed'}}
    document.getElementById('captureDetected').onclick=()=>annotatedCanvas.toBlob(blob=>persistCapture2(blob),'image/jpeg',.9);
    document.getElementById('sendFallback').onclick=()=>{const file=document.getElementById('fallback').files[0];if(!file){result.textContent='Choose a photo first.';return}const image=new Image();image.onload=()=>{sourceCanvas.width=image.naturalWidth;sourceCanvas.height=image.naturalHeight;sourceCanvas.getContext('2d').drawImage(image,0,0);previewFrame2(file)};image.src=URL.createObjectURL(file)};
    document.getElementById('start').onclick=async()=>{if(!window.isSecureContext||!navigator.mediaDevices?.getUserMedia){result.textContent='Continuous camera/GPS is blocked on HTTP. Reopen this page over HTTPS.';return}try{const camera=document.getElementById('video');camera.onloadedmetadata=()=>{camera.play().catch(()=>{});result.textContent='Camera ready. Analyzing first frame…';setTimeout(previewFrameFromCamera2,250)};stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'}},audio:false});camera.srcObject=stream;camera.play().catch(()=>{});if(navigator.geolocation)navigator.geolocation.watchPosition(setPosition,e=>gps.textContent='GPS unavailable: '+e.message,{enableHighAccuracy:true});document.getElementById('captureDetected').disabled=true;setTimeout(()=>{if(!previewBusy&&!lastPreviewData)previewFrameFromCamera2()},1000)}catch(e){result.textContent='Camera/GPS permission failed: '+e.message;}};
    document.getElementById('sendAgain').onclick=()=>{if(stream)stream.getTracks().forEach(track=>track.stop());window.location.href=window.location.pathname+'?new_session='+Date.now()};
    </script></div></body></html>"""


@app.get("/geocode/search")
def geocode_search(q: str):
    """Address autocomplete backed by OpenStreetMap Nominatim."""
    if len(q.strip()) < 3:
        return []
    try:
        response = requests.get("https://nominatim.openstreetmap.org/search", params={"q": f"{q}, Bengaluru, India", "format": "jsonv2", "limit": 5, "countrycodes": "in"}, headers={"User-Agent": "EVS-local-demo/1.0"}, timeout=8)
        response.raise_for_status()
        return [{"display_name": item.get("display_name", ""), "latitude": item.get("lat"), "longitude": item.get("lon")} for item in response.json()]
    except requests.RequestException:
        return []


@app.post("/demo/observations")
async def demo_observation(image: UploadFile = File(...), session_id: str = Form(...), latitude: float | None = Form(default=None), longitude: float | None = Form(default=None), address: str = Form(default=""), preview_json: str = Form(default="")):
    """Unauthenticated local-LAN demo endpoint for phone capture."""
    global detector
    if session_id in demo_completed_sessions and session_id in demo_latest:
        return demo_latest[session_id]
    existing_id = demo_sessions.get(session_id)
    existing = store.get_incident(existing_id) if existing_id else None
    if existing and existing["status"] != "Resolved":
        previous = demo_latest.get(session_id, {}).get("image_path")
        if previous:
            previous_path = Path(previous).resolve()
            upload_root = UPLOAD_DIR.resolve()
            if previous_path.parent == upload_root:
                for candidate in (previous_path, previous_path.with_name(previous_path.name.replace("_redacted", ""))):
                    candidate.unlink(missing_ok=True)
    payload = await image.read()
    path = UPLOAD_DIR / f"demo_{__import__('secrets').token_hex(8)}.jpg"
    path.write_bytes(payload)
    clean_path = path.with_name(path.stem + "_redacted.jpg")
    preview = {}
    try:
        preview = json.loads(preview_json) if preview_json else {}
    except json.JSONDecodeError:
        preview = {}
    try:
        import cv2
        frame = cv2.imread(str(path))
        cv2.imwrite(str(clean_path), blur_faces_and_plates(frame) if frame is not None else frame)
    except Exception:
        clean_path = path
    if preview.get("classes") is not None:
        counts = {str(k): int(v) for k, v in preview.get("classes", {}).items()}
        detection_details = preview.get("detection_details", [])
        detections_count = int(preview.get("detections", sum(counts.values())))
    else:
        try:
            detector = detector or Detector(load_config().detector, garbage_only=False)
            detections = detector.run(clean_path)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"local detector unavailable: {exc}") from exc
        counts = {}
        for detection in detections:
            counts[detection.class_name] = counts.get(detection.class_name, 0) + 1
        detection_details = [{"class_name": detection.class_name, "confidence": round(detection.confidence, 4), "bbox": list(detection.bbox_xyxy)} for detection in detections]
        detections_count = len(detections)
    summary = service.analyze_segment(counts, segment_length_m=100, strip_width_m=2)
    cri = calculate_cri(counts, summary.area_m2)
    gdi = (sum(counts.values()) / summary.area_m2) * 20 if summary.area_m2 else 0
    ward = route_ward(latitude, longitude)
    data = {"latitude": latitude, "longitude": longitude, "ward_id": ward, "gdi": round(gdi, 2), "cri": cri.cri, "cri_band": cri.band, "image_path": str(clean_path), "address": address, "detections": detections_count, "baseline_count": detections_count, "classes": counts, "detection_details": detection_details}
    demo_user = store.ensure_demo_user()
    incident_id = demo_sessions.get(session_id)
    incident = existing
    if incident is None or incident["status"] == "Resolved":
        incident = store.create_incident({"reporter_id": demo_user["id"], **data})
        demo_sessions[session_id] = incident["id"]
    else:
        incident = store.update_incident_metrics(incident["id"], data)
    data.update({"incident_id": incident["id"], "status": incident["status"]})
    demo_latest[session_id] = data
    demo_completed_sessions.add(session_id)
    notifications.dispatch(incident)
    return data


@app.post("/demo/preview")
async def demo_preview(image: UploadFile = File(...)):
    """Analyze a live frame without persisting an incident or image."""
    global detector
    import cv2
    import numpy as np
    payload = await image.read()
    frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="could not decode preview frame")
    try:
        detector = detector or Detector(load_config().detector, garbage_only=False)
        detections = detector.run(frame)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"local detector unavailable: {exc}") from exc
    counts: dict[str, int] = {}
    details = []
    for detection in detections:
        counts[detection.class_name] = counts.get(detection.class_name, 0) + 1
        details.append({"class_name": detection.class_name, "confidence": round(detection.confidence, 4), "bbox": list(detection.bbox_xyxy)})
    summary = service.analyze_segment(counts, segment_length_m=100, strip_width_m=2)
    cri = calculate_cri(counts, summary.area_m2)
    annotated_image = None
    try:
        import cv2
        annotated = frame.copy()
        for detection in detections:
            x1, y1, x2, y2 = [int(value) for value in detection.bbox_xyxy]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (184, 239, 87), max(2, annotated.shape[1] // 320))
            label = f"{detection.class_name} {detection.confidence * 100:.0f}%"
            cv2.putText(annotated, label, (max(0, x1), max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, annotated.shape[1] / 1100), (184, 239, 87), 2, cv2.LINE_AA)
        ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if ok:
            annotated_image = base64.b64encode(encoded.tobytes()).decode("ascii")
    except Exception:
        annotated_image = None
    return {"detections": len(detections), "classes": counts, "detection_details": details, "annotated_image": annotated_image, "gdi": round((sum(counts.values()) / summary.area_m2) * 20, 2) if summary.area_m2 else 0, "cri": cri.cri, "cri_band": cri.band}


@app.get("/demo/latest")
def demo_latest_observation(session_id: str):
    latest = demo_latest.get(session_id)
    if not latest:
        return {"status": "waiting"}
    current = store.get_incident(latest.get("incident_id")) if latest.get("incident_id") else None
    if current:
        latest = {**latest, "status": current["status"]}
        demo_latest[session_id] = latest
    return latest


def current_user(authorization: str | None = Header(default=None)):
    token = authorization.removeprefix("Bearer ").strip() if authorization else ""
    user = sessions.get(token)
    if not user:
        raise HTTPException(status_code=401, detail="login required")
    return user


@app.post("/auth/register")
def register(request: RegisterRequest):
    if request.role not in {"citizen", "volunteer"}:
        raise HTTPException(status_code=403, detail="self-registration is limited to citizen and NGO volunteer accounts")
    try:
        return store.create_user(request.email, request.password, request.role, request.ward_id, request.username)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/auth/login")
def login(request: LoginRequest):
    try:
        user = store.authenticate(request.email, request.password)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not user:
        raise HTTPException(status_code=401, detail="invalid credentials")
    token = __import__("secrets").token_urlsafe(24)
    sessions[token] = user
    return {"access_token": token, "token_type": "bearer", "user": {k: user[k] for k in ("id", "email", "role", "ward_id")}}


@app.post("/reports/upload")
async def upload_report(image: UploadFile = File(...), latitude: float | None = Form(default=None), longitude: float | None = Form(default=None), item_counts: str = Form(default="{}"), user=Depends(current_user)):
    if user["role"] not in {"citizen", "volunteer"}:
        raise HTTPException(status_code=403, detail="citizen or volunteer login required")
    payload = await image.read()
    path = UPLOAD_DIR / f"report_{__import__('secrets').token_hex(8)}_{Path(image.filename or 'upload.jpg').name}"
    path.write_bytes(payload)
    original_exif = extract_exif_gps(path)
    try:
        import cv2
        original = cv2.imread(str(path))
        if original is not None:
            redacted = path.with_name(path.stem + "_redacted" + path.suffix)
            cv2.imwrite(str(redacted), blur_faces_and_plates(original))
            path = redacted
    except Exception:
        pass
    exif = original_exif
    latitude, longitude = exif or (latitude, longitude)
    try:
        counts = {str(k): int(v) for k, v in __import__("json").loads(item_counts).items()}
    except (TypeError, ValueError, __import__("json").JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="item_counts must be JSON object") from exc
    global detector
    if not counts:
        try:
            detector = detector or Detector(load_config().detector, garbage_only=False)
            detections = detector.run(path)
            counts = {}
            for detection in detections:
                counts[detection.class_name] = counts.get(detection.class_name, 0) + 1
        except Exception:
            # Uploads remain reviewable even when local inference is unavailable.
            counts = {}
    segment = service.analyze_segment(counts, segment_length_m=100, strip_width_m=2)
    cri = calculate_cri(counts, segment.area_m2)
    ward = route_ward(latitude, longitude)
    gdi = (sum(counts.values()) / segment.area_m2) * 20 if segment.area_m2 else 0
    incident = store.create_incident({"reporter_id": user["id"], "latitude": latitude, "longitude": longitude, "ward_id": ward, "gdi": round(gdi, 2), "cri": cri.cri, "cri_band": cri.band, "image_path": str(path), "baseline_count": sum(counts.values())})
    nearby = find_nearby(store.list_incidents(), latitude, longitude) if latitude is not None and longitude is not None else []
    notifications.dispatch(incident)
    return {"incident": incident, "nearby_incidents": len(nearby), "cri": cri.__dict__, "exif_gps_used": exif is not None}


@app.get("/incidents")
def incidents(user=Depends(current_user)):
    ward_id = user.get("ward_id") if user["role"] == "bbmp_officer" else None
    reporter_id = user["id"] if user["role"] == "citizen" else None
    return {"incidents": store.list_incidents(ward_id, reporter_id)}


@app.patch("/incidents/{incident_id}/status")
def set_status(incident_id: int, status: str, user=Depends(current_user)):
    if user["role"] not in {"bbmp_officer", "volunteer"}:
        raise HTTPException(status_code=403, detail="BBMP officer or NGO volunteer login required")
    if status == "Resolved" and user["role"] != "bbmp_officer":
        raise HTTPException(status_code=403, detail="only a BBMP officer can mark an incident resolved")
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail="incident not found")
    if status == "Assigned" and not store.list_assignments(incident_id):
        raise HTTPException(status_code=409, detail="use the assignment action before setting Assigned")
    if status == "Resolved" and incident["status"] != "Assigned":
        raise HTTPException(status_code=409, detail="assign at least one crew before resolving this incident")
    if status == "Resolved" and not store.list_assignments(incident_id):
        raise HTTPException(status_code=409, detail="assign at least one crew before resolving this incident")
    updated = store.update_status(incident_id, status)
    if status == "Resolved":
        store.award_completion(incident_id)
        store.add_notification(incident["reporter_id"], "resolution", "Incident resolved", f"Incident #{incident_id} was resolved by BBMP.", incident_id)
    return updated


@app.post("/incidents/{incident_id}/assign")
def assign_incident(incident_id: int, assignee: str = Form(...), user=Depends(current_user)):
    if user["role"] not in {"bbmp_officer", "volunteer", "bbmp_worker"}:
        raise HTTPException(status_code=403, detail="operations worker login required")
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail="incident not found")
    if incident["status"] == "Resolved":
        raise HTTPException(status_code=409, detail="resolved incidents cannot be assigned; create a new incident")
    if user["role"] == "volunteer" and incident["status"] != "Open":
        raise HTTPException(status_code=409, detail="this task has already been taken up; only BBMP can manage further assignment")
    if user["role"] == "bbmp_worker" and incident["status"] != "Open":
        raise HTTPException(status_code=409, detail="this employee task has already been taken up")
    if not assignee.strip():
        raise HTTPException(status_code=422, detail="enter a crew email or Telegram chat ID")
    worker = store.get_user_by_email(assignee.strip())
    if not worker or worker["role"] not in {"volunteer", "bbmp_worker"}:
        raise HTTPException(status_code=422, detail="assignee must be a verified NGO worker or BBMP employee")
    if user["role"] in {"volunteer", "bbmp_worker"} and worker["id"] != user["id"]:
        raise HTTPException(status_code=403, detail="workers can only claim tasks for their own account")
    assignment = store.add_assignment(incident_id, assignee, user["id"])
    updated = store.update_status(incident_id, "Assigned")
    store.add_notification(worker["id"], "assignment", "Task assigned", f"Incident #{incident_id} is assigned to you.", incident_id)
    store.add_notification(incident["reporter_id"], "assignment", "Worker assigned", f"A verified worker was assigned to incident #{incident_id}.", incident_id)
    notifications.dispatch(updated, email=assignee if "@" in assignee else None, telegram_chat_id=assignee if assignee.isdigit() else None)
    return {"incident": updated, "assigned_to": assignee, "assignment": assignment, "assignments": store.list_assignments(incident_id)}


@app.get("/incidents/{incident_id}/assignments")
def incident_assignments(incident_id: int, user=Depends(current_user)):
    if user["role"] not in {"bbmp_officer", "volunteer", "bbmp_worker"}:
        raise HTTPException(status_code=403, detail="operations login required")
    if not store.get_incident(incident_id):
        raise HTTPException(status_code=404, detail="incident not found")
    return {"assignments": store.list_assignments(incident_id)}


@app.post("/incidents/{incident_id}/closeout-session")
def create_closeout_session(incident_id: int, user=Depends(current_user)):
    if user["role"] not in {"volunteer", "bbmp_worker"}:
        raise HTTPException(status_code=403, detail="only an NGO worker or BBMP employee can start cleanup capture")
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail="incident not found")
    if incident["status"] != "Assigned":
        raise HTTPException(status_code=409, detail="the incident must be Assigned before cleanup proof can be captured")
    assigned = {row.get("worker_id") for row in store.list_assignments(incident_id)}
    if user["id"] not in assigned:
        raise HTTPException(status_code=403, detail="you are not assigned to this incident")
    return store.create_closeout_session(incident_id, user["id"])


@app.post("/incidents/{incident_id}/closeout-session/refresh")
def refresh_closeout_session(incident_id: int, worker_session: str):
    previous = store.get_closeout_session(worker_session)
    incident = store.get_incident(incident_id)
    if not previous or previous["incident_id"] != incident_id or not incident or incident["status"] != "Assigned":
        raise HTTPException(status_code=409, detail="a fresh link is available only while the incident remains Assigned")
    assigned = {row.get("worker_id") for row in store.list_assignments(incident_id)}
    if previous["worker_id"] not in assigned:
        raise HTTPException(status_code=403, detail="worker is not assigned to this incident")
    return store.create_closeout_session(incident_id, previous["worker_id"])


@app.get("/mobile/closeout", response_class=HTMLResponse)
def mobile_closeout_page(incident_id: int, worker_session: str):
    html = """<!doctype html><html><head><meta name='viewport' content='width=device-width,initial-scale=1'><title>EVS Cleanup Proof</title><style>body{font-family:system-ui;margin:0;background:#092014;color:#f3f7ed;padding:18px}.card{max-width:560px;margin:auto}button{padding:14px 18px;border:0;border-radius:10px;background:#b8ef57;font-weight:700;margin:6px 0}button:disabled{opacity:.45}video,canvas{width:100%;border-radius:12px;background:#152c1d}input{padding:12px;width:100%;box-sizing:border-box;margin:5px 0;border-radius:8px;border:1px solid #496b50;background:#102719;color:white}.muted{color:#b7c8b2}.result{background:#102719;border:1px solid #496b50;border-radius:14px;padding:14px;margin-top:16px;white-space:pre-wrap}</style></head><body><div class='card'><h1>EVS Cleanup Proof</h1><p class='muted'>Incident #__INCIDENT__. Live frames are temporary; only the final image is submitted.</p><button id='start'>Start camera + live GPS</button><button id='capture' disabled>Capture and submit cleanup proof</button><video id='video' autoplay playsinline></video><canvas id='canvas' hidden></canvas><p id='gps' class='muted'>GPS: waiting for permission</p><p id='live'>Live detection: waiting</p><hr><p class='muted'>Camera fallback</p><input id='fallback' type='file' accept='image/*' capture='environment'><button id='sendFallback'>Submit selected cleanup photo</button><div id='result' class='result'>No cleanup proof submitted.</div></div><script>const incidentId=__INCIDENT_ID__,workerToken=__TOKEN__;let stream=null,lat=null,lon=null;const video=document.getElementById('video'),canvas=document.getElementById('canvas'),gps=document.getElementById('gps'),live=document.getElementById('live'),result=document.getElementById('result');function setPosition(p){lat=p.coords.latitude;lon=p.coords.longitude;gps.textContent='GPS: '+lat.toFixed(6)+', '+lon.toFixed(6)}function preview(){if(!video.videoWidth)return;canvas.width=video.videoWidth;canvas.height=video.videoHeight;canvas.getContext('2d').drawImage(video,0,0);canvas.toBlob(async blob=>{const fd=new FormData();fd.append('image',blob,'preview.jpg');try{const r=await fetch('/demo/preview',{method:'POST',body:fd});const d=await r.json();live.textContent='Live detection: '+(d.detections||0)+' object(s) · CRI '+(d.cri||0)}catch(e){live.textContent='Live detection unavailable'}},'image/jpeg',.75)}function submit(blob,name){const fd=new FormData();fd.append('after_image',blob,name);if(lat!==null)fd.append('latitude',lat);if(lon!==null)fd.append('longitude',lon);result.textContent='Submitting cleanup proof...';fetch('/incidents/'+incidentId+'/closeout-upload?worker_session='+encodeURIComponent(workerToken),{method:'POST',body:fd}).then(async r=>{const d=await r.json();if(!r.ok)throw new Error(d.detail||'upload failed');result.textContent=(d.outcome==='auto_resolved'?'Automatically resolved. ':d.outcome==='review_required'?'Submitted for BBMP review. ':'Rejected; please recapture at the same place. ')+JSON.stringify(d.verification,null,2)}).catch(e=>result.textContent='Upload failed: '+e.message)}document.getElementById('start').onclick=async()=>{try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'}},audio:false});video.srcObject=stream;if(navigator.geolocation)navigator.geolocation.watchPosition(setPosition,e=>gps.textContent='GPS unavailable: '+e.message,{enableHighAccuracy:true});document.getElementById('capture').disabled=false;preview();setInterval(preview,4000)}catch(e){result.textContent='Camera permission failed: '+e.message}};document.getElementById('capture').onclick=()=>{canvas.width=video.videoWidth;canvas.height=video.videoHeight;canvas.getContext('2d').drawImage(video,0,0);canvas.toBlob(b=>submit(b,'cleanup.jpg'),'image/jpeg',.92)};document.getElementById('sendFallback').onclick=()=>{const f=document.getElementById('fallback').files[0];if(f)submit(f,f.name);else result.textContent='Choose a cleanup photo first.'}</script></body></html>"""
    html = html.replace("</head>", "<style>.success{position:fixed;inset:0;z-index:20;background:#092014;display:flex;align-items:center;justify-content:center;text-align:center;padding:20px;overflow:auto}.success[hidden]{display:none}.success>div{width:min(680px,100%);text-align:left}.success h1{text-align:center;color:#b8ef57}.success-card{background:#102719;border:1px solid #496b50;border-radius:16px;padding:14px;margin:18px 0}.success-table{width:100%;border-collapse:collapse}.success-table th,.success-table td{padding:10px 8px;border-bottom:1px solid #315238;text-align:left}.success-table th{color:#b8ef57}</style></head>")
    enhancement = """<div id='closeoutSuccess' class='success' hidden><div><h1>✅ Cleanup proof uploaded</h1><p>The image and GPS were sent to BBMP for cleanup verification.</p><div id='closeoutSummary' class='success-card'></div><button id='closeoutDone'>Capture another cleanup proof</button><p class='muted'>A new capture requires a fresh link from the worker dashboard.</p></div></div><script>const oldCloseoutResult=window.submit;window.submit=async function(blob,name){const fd=new FormData();fd.append('after_image',blob,name);if(lat!==null)fd.append('latitude',lat);if(lon!==null)fd.append('longitude',lon);result.textContent='Uploading cleanup proof...';try{const response=await fetch('/incidents/'+incidentId+'/closeout-upload?worker_session='+encodeURIComponent(workerToken),{method:'POST',body:fd});const data=await response.json();if(!response.ok)throw new Error(data.detail||'upload failed');const v=data.verification||{};document.getElementById('closeoutSummary').innerHTML='<table class="success-table"><tr><th>Field</th><th>Value</th></tr><tr><td>Incident</td><td>#'+incidentId+'</td></tr><tr><td>Result</td><td>'+String(data.outcome||'submitted').replaceAll('_',' ')+'</td></tr><tr><td>GPS distance</td><td>'+(v.distance_m??'Unavailable')+' m</td></tr><tr><td>Image similarity</td><td>'+((Number(v.image_similarity||0)*100).toFixed(1))+'%</td></tr><tr><td>Before / after detections</td><td>'+v.before_item_count+' / '+v.after_item_count+'</td></tr><tr><td>Reduction</td><td>'+v.drop_percent+'%</td></tr><tr><td>BBMP review</td><td>'+(data.outcome==='auto_resolved'?'Not required — automatically resolved':'Required — sent to BBMP')+'</td></tr></table>';if(stream)stream.getTracks().forEach(track=>track.stop());document.getElementById('closeoutSuccess').hidden=false}catch(error){result.textContent='Upload failed: '+error.message}};document.getElementById('closeoutDone').onclick=()=>{document.getElementById('closeoutSuccess').hidden=true;result.textContent='Generate a fresh cleanup link from the worker dashboard before capturing again.'};</script>"""
    html = html.replace("const incidentId=__INCIDENT_ID__,workerToken=__TOKEN__;", "const incidentId=__INCIDENT_ID__;let workerToken=__TOKEN__;")
    html = html.replace("<video id='video' autoplay playsinline></video><canvas id='canvas' hidden></canvas>", "<video id='video' autoplay playsinline></video><canvas id='annotated'></canvas><canvas id='canvas' hidden></canvas>")
    overlay_script = """<script>const annotated=document.getElementById('annotated');let cleanupDetails=[];function drawCleanupBoxes(){if(!video.videoWidth)return;annotated.width=video.videoWidth;annotated.height=video.videoHeight;const c=annotated.getContext('2d');c.drawImage(canvas,0,0);c.lineWidth=Math.max(3,annotated.width/320);c.font=Math.max(18,annotated.width/35)+'px sans-serif';cleanupDetails.forEach(d=>{const b=d.bbox||[];if(b.length!==4)return;c.strokeStyle='#b8ef57';c.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);const label=d.class_name+' '+Math.round((d.confidence||0)*100)+'%';c.fillStyle='#b8ef57';c.fillRect(b[0],Math.max(24,b[1]-28),c.measureText(label).width+12,26);c.fillStyle='#092014';c.fillText(label,b[0]+6,Math.max(19,b[1]-8))})}async function cleanupPreview(){if(!video.videoWidth){live.textContent='Live detection: camera warming up...';return}canvas.width=video.videoWidth;canvas.height=video.videoHeight;canvas.getContext('2d').drawImage(video,0,0);const blob=await new Promise(r=>canvas.toBlob(r,'image/jpeg',.78));const fd=new FormData();fd.append('image',blob,'preview.jpg');try{const r=await fetch('/demo/preview',{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw new Error();cleanupDetails=d.detection_details||[];drawCleanupBoxes();live.textContent='Live detection: '+(d.detections||0)+' object(s) · CRI '+(d.cri||0)}catch(e){live.textContent='Live detection unavailable'}}document.getElementById('start').onclick=async()=>{try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'}},audio:false});video.srcObject=stream;video.onloadedmetadata=()=>{cleanupPreview();setInterval(cleanupPreview,4000)};if(navigator.geolocation)navigator.geolocation.watchPosition(setPosition,e=>gps.textContent='GPS unavailable: '+e.message,{enableHighAccuracy:true});document.getElementById('capture').disabled=false}catch(e){result.textContent='Camera permission failed: '+e.message}};document.getElementById('capture').onclick=()=>{drawCleanupBoxes();annotated.toBlob(b=>window.submit(b,'cleanup_annotated.jpg'),'image/jpeg',.92)};</script>"""
    enhancement = overlay_script + enhancement
    final_overlay = """<script>window.submit=async function(blob,name){const fd=new FormData();fd.append('after_image',blob,name);if(lat!==null)fd.append('latitude',lat);if(lon!==null)fd.append('longitude',lon);result.textContent='Uploading cleanup proof...';try{const response=await fetch('/incidents/'+incidentId+'/closeout-upload?worker_session='+encodeURIComponent(workerToken),{method:'POST',body:fd});const data=await response.json();if(!response.ok)throw new Error(data.detail||'upload failed');const v=data.verification||{};const classes=Object.entries(v.after_classes||{}).map(([k,n])=>k+': '+n).join(', ')||'None detected';const rows=[['Incident','#'+incidentId],['Result',String(data.outcome||'submitted').replaceAll('_',' ')],['Status',(data.incident||{}).status||'Assigned'],['GPS distance',(v.distance_m??'Unavailable')+' m'],['Location match',v.location_match?'Yes':'No'],['Image similarity',(Number(v.image_similarity||0)*100).toFixed(1)+'%'],['Before detections',v.before_item_count],['After detections',v.after_item_count],['Waste reduction',v.drop_percent+'%'],['Cleaned-area GDI',v.after_gdi],['Cleaned-area CRI',v.after_cri+' ('+v.after_cri_band+')'],['Detected classes',classes],['Ward',v.after_ward||'unassigned'],['BBMP action',data.outcome==='auto_resolved'?'Automatically resolved':'Sent to BBMP for review']];document.getElementById('closeoutSummary').innerHTML='<table class="success-table"><tr><th>Cleanup report</th><th>Value</th></tr>'+rows.map(r=>'<tr><td>'+r[0]+'</td><td>'+r[1]+'</td></tr>').join('')+'</table>';if(stream)stream.getTracks().forEach(track=>track.stop());document.getElementById('closeoutSuccess').hidden=false;document.getElementById('closeoutDone').textContent=data.outcome==='auto_resolved'?'Done':'Resubmit cleanup proof'}catch(error){result.textContent='Upload failed: '+error.message}};document.getElementById('closeoutDone').onclick=async()=>{if(document.getElementById('closeoutDone').textContent==='Done'){document.getElementById('closeoutSuccess').hidden=true;return}try{const r=await fetch('/incidents/'+incidentId+'/closeout-session/refresh?worker_session='+encodeURIComponent(workerToken),{method:'POST'});const d=await r.json();if(!r.ok)throw new Error(d.detail||'incident is no longer open');workerToken=d.token;document.getElementById('closeoutSuccess').hidden=true;result.textContent='Fresh cleanup session ready. Start the camera and capture again.'}catch(e){result.textContent='Resubmit unavailable: '+e.message;document.getElementById('closeoutSuccess').hidden=true}};</script>"""
    html = html.replace("</body>", enhancement + final_overlay + "</body>")
    return html.replace("__INCIDENT__", str(incident_id)).replace("__INCIDENT_ID__", str(incident_id)).replace("__TOKEN__", json.dumps(worker_session))


@app.post("/incidents/{incident_id}/closeout-upload")
async def closeout_upload(incident_id: int, worker_session: str, after_image: UploadFile = File(...), latitude: float | None = Form(default=None), longitude: float | None = Form(default=None)):
    session = store.get_closeout_session(worker_session)
    if not session or session["incident_id"] != incident_id or session.get("used_at"):
        raise HTTPException(status_code=401, detail="invalid, expired, or already used cleanup link")
    if datetime.fromisoformat(session["expires_at"]) < datetime.now(timezone.utc):
        raise HTTPException(status_code=401, detail="cleanup link expired; generate a new link")
    incident = store.get_incident(incident_id)
    if not incident or incident["status"] != "Assigned":
        raise HTTPException(status_code=409, detail="incident is no longer available for cleanup proof")
    assigned = {row.get("worker_id") for row in store.list_assignments(incident_id)}
    if session["worker_id"] not in assigned:
        raise HTTPException(status_code=403, detail="worker is not assigned to this incident")
    path = UPLOAD_DIR / f"closeout_{__import__('secrets').token_hex(8)}_{Path(after_image.filename or 'cleanup.jpg').name}"
    path.write_bytes(await after_image.read())
    exif = extract_exif_gps(path)
    after_lat, after_lon = exif or (latitude, longitude)
    clean_path = path.with_name(path.stem + "_redacted" + path.suffix)
    try:
        import cv2
        image = cv2.imread(str(path))
        if image is not None:
            cv2.imwrite(str(clean_path), blur_faces_and_plates(image))
        else:
            clean_path = path
    except Exception:
        clean_path = path
    before_count = incident.get("baseline_count")
    if before_count is None:
        before_count = max(1, round((incident.get("gdi") or 0) * 10))
    after_counts = {}
    after_details = []
    detection_ok = False
    try:
        global detector
        detector = detector or Detector(load_config().detector, garbage_only=False)
        detections = detector.run(clean_path)
        after_count = len(detections)
        for detection in detections:
            after_counts[detection.class_name] = after_counts.get(detection.class_name, 0) + 1
            after_details.append({"class_name": detection.class_name, "confidence": round(detection.confidence, 4), "bbox": list(detection.bbox_xyxy)})
        detection_ok = True
    except Exception:
        after_count = before_count if 'before_count' in locals() else 0
    distance = None if after_lat is None or after_lon is None or incident.get("latitude") is None else distance_m(incident["latitude"], incident["longitude"], after_lat, after_lon)
    similarity = compare_cleanup_images(incident.get("image_path"), clean_path)
    drop = 100.0 if before_count == 0 else max(0.0, (before_count - after_count) / before_count * 100)
    location_ok = distance is not None and distance <= 50
    image_ok = similarity >= 0.35
    strong_cleanup = drop >= 80 and after_count <= max(1, round(before_count * 0.2))
    moderate_cleanup = drop >= 20
    if location_ok and image_ok and detection_ok and strong_cleanup:
        outcome = "auto_resolved"
    elif location_ok and similarity >= 0.25 and detection_ok and moderate_cleanup:
        outcome = "review_required"
    else:
        outcome = "rejected"
    verification = {"distance_m": round(distance, 2) if distance is not None else None, "location_match": location_ok, "image_similarity": similarity, "image_match": image_ok, "detection_ok": detection_ok, "before_item_count": before_count, "after_item_count": after_count, "drop_percent": round(drop, 2), "outcome": outcome}
    store.record_closeout({"incident_id": incident_id, "worker_id": session["worker_id"], "latitude": after_lat, "longitude": after_lon, "distance_m": verification["distance_m"], "similarity": similarity, "before_count": before_count, "after_count": after_count, "drop_percent": round(drop, 2), "outcome": outcome, "after_image_path": str(clean_path)})
    if outcome != "rejected":
        with store._connect() as db:
            db.execute("UPDATE closeout_sessions SET used_at=? WHERE token=?", (datetime.now(timezone.utc).isoformat(), worker_session))
    for officer in store.list_users_by_role("bbmp_officer"):
        store.add_notification(officer["id"], "closeout", "Cleanup proof submitted", f"Incident #{incident_id}: {outcome.replace('_', ' ')}.", incident_id)
    if outcome == "auto_resolved":
        store.update_status(incident_id, "Resolved")
        store.award_completion(incident_id)
        store.add_notification(incident["reporter_id"], "resolution", "Incident automatically resolved", f"Incident #{incident_id} passed location and cleanup verification.", incident_id)
    else:
        store.add_notification(session["worker_id"], "closeout", "Cleanup proof result", f"Incident #{incident_id}: {outcome.replace('_', ' ')}.", incident_id)
    after_segment = service.analyze_segment(after_counts, segment_length_m=100, strip_width_m=2)
    after_cri = calculate_cri(after_counts, after_segment.area_m2)
    after_gdi = round((sum(after_counts.values()) / after_segment.area_m2) * 20, 2) if after_segment.area_m2 else 0
    verification.update({"after_classes": after_counts, "after_detection_details": after_details, "after_gdi": after_gdi, "after_cri": after_cri.cri, "after_cri_band": after_cri.band, "after_ward": incident.get("ward_id") or "unassigned"})
    return {"incident": store.get_incident(incident_id), "verification": verification, "outcome": outcome}


def profile_payload(profile: dict | None):
    if not profile:
        return profile
    result = dict(profile)
    if result.get("photo_path"):
        result["photo_url"] = f"/media/profiles/{Path(result['photo_path']).name}"
    return result


@app.get("/me/profile")
def my_profile(user=Depends(current_user)):
    profile = store.get_profile(user["id"])
    if not profile:
        profile = store.create_profile(user["id"], user["email"].split("@")[0], user["email"].split("@")[0], verified=user["role"] in {"volunteer", "bbmp_worker"})
    return {"user": user, "profile": profile_payload(profile), "certificates": store.list_certificates(user["id"]), "badges": store.list_badges(user["id"])}


@app.patch("/me/profile")
def update_profile(payload: dict, user=Depends(current_user)):
    try:
        return profile_payload(store.update_profile(user["id"], payload))
    except Exception as exc:
        if "UNIQUE constraint failed: user_profiles.username" in str(exc):
            raise HTTPException(status_code=409, detail="That username is already taken.") from exc
        raise


@app.post("/me/profile/photo")
async def update_profile_photo(photo: UploadFile = File(...), user=Depends(current_user)):
    safe_name = Path(photo.filename or "profile.jpg").suffix.lower() or ".jpg"
    path = PROFILE_DIR / f"profile_{user['id']}_{__import__('secrets').token_hex(6)}{safe_name}"
    path.write_bytes(await photo.read())
    return profile_payload(store.update_profile(user["id"], {"photo_path": str(path)}))


@app.get("/users/search")
def search_users(q: str, user=Depends(current_user)):
    if len(q.strip()) < 2:
        return {"profiles": []}
    return {"profiles": store.search_profiles(q)}


@app.get("/notifications")
def notifications_for_user(user=Depends(current_user)):
    return {"notifications": store.list_notifications(user["id"])}


@app.post("/messages")
def send_message(payload: dict, user=Depends(current_user)):
    recipient_id = int(payload.get("recipient_id", 0))
    body = str(payload.get("body", "")).strip()
    if not recipient_id or not body:
        raise HTTPException(status_code=422, detail="recipient_id and body are required")
    return store.send_message(user["id"], recipient_id, body, payload.get("incident_id"))


@app.get("/certificates/verify/{qr_token}")
def verify_certificate(qr_token: str):
    certificate = store.get_certificate(qr_token)
    if not certificate:
        raise HTTPException(status_code=404, detail="certificate not found")
    incident = store.get_incident(certificate["incident_id"])
    return {"certificate": certificate, "incident": incident}


@app.post("/incidents/{incident_id}/verify")
def verify(incident_id: int, request: VerifyRequest, user=Depends(current_user)):
    if user["role"] != "bbmp_officer":
        raise HTTPException(status_code=403, detail="BBMP officer login required")
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail="incident not found")
    if incident["status"] != "Assigned" or not store.list_assignments(incident_id):
        raise HTTPException(status_code=409, detail="assign at least one crew before verification or resolution")
    result = verify_cleanup(incident, {"latitude": request.after_latitude, "longitude": request.after_longitude, "item_count": request.after_item_count}, max_distance_m=50)
    if result["verified"]:
        store.update_status(incident_id, "Resolved")
        store.award_completion(incident_id)
        store.add_notification(incident["reporter_id"], "resolution", "Incident resolved", f"Incident #{incident_id} was verified and resolved by BBMP.", incident_id)
    return {"incident": store.get_incident(incident_id), "verification": result}


@app.post("/incidents/{incident_id}/verify-upload")
async def verify_upload(incident_id: int, after_image: UploadFile = File(...), user=Depends(current_user)):
    if user["role"] != "bbmp_officer":
        raise HTTPException(status_code=403, detail="BBMP officer login required")
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail="incident not found")
    if incident["status"] != "Assigned" or not store.list_assignments(incident_id):
        raise HTTPException(status_code=409, detail="assign at least one crew before verification or resolution")
    path = UPLOAD_DIR / f"after_{__import__('secrets').token_hex(8)}_{Path(after_image.filename or 'after.jpg').name}"
    path.write_bytes(await after_image.read())
    exif = extract_exif_gps(path)
    clean_path = path.with_name(path.stem + "_redacted" + path.suffix)
    try:
        import cv2
        image = cv2.imread(str(path))
        if image is not None:
            cv2.imwrite(str(clean_path), blur_faces_and_plates(image))
    except Exception:
        clean_path = path
    try:
        global detector
        detector = detector or Detector(load_config().detector, garbage_only=False)
        detections = detector.run(clean_path)
        after_count = len(detections)
    except Exception:
        after_count = 0
    before_count = round((incident.get("gdi") or 0) * 200 / 20)
    result = verify_cleanup(incident, {"latitude": exif[0] if exif else None, "longitude": exif[1] if exif else None, "item_count": after_count})
    result["after_item_count"] = after_count
    result["before_item_count"] = before_count
    if result["verified"]:
        store.update_status(incident_id, "Resolved")
        store.award_completion(incident_id)
        store.add_notification(incident["reporter_id"], "resolution", "Incident resolved", f"Incident #{incident_id} was verified and resolved by BBMP.", incident_id)
    return {"incident": store.get_incident(incident_id), "verification": result, "redacted_image": str(clean_path)}
