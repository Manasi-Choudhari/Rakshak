"""
RAKSHAK v2 — Ambulance Siren Detection Backend
FastAPI server with real-time audio inference + Emergency Traffic WebSocket
"""

import os
import json
import asyncio
import tempfile
import logging
from pathlib import Path
from typing import Optional, Set

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from model_loader import load_model, get_device
from audio_utils import preprocess_audio, convert_to_wav, extract_audio_from_video
from traffic_controller import controller as traffic_ctrl, TrafficState, TrafficEvent

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("rakshak")

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="RAKSHAK Siren Detection API", version="3.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ─── Globals ──────────────────────────────────────────────────────────────────
MODEL = None
DEVICE = None
CLASS_NAMES = ["ambulance", "background", "firetruck"]
MODEL_PATH = Path(__file__).parent / "best_siren_model.pt"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v"}
NEEDS_FFMPEG_AUDIO = {".webm", ".ogg", ".opus", ".m4a", ".aac", ".flac", ".wma", ".3gp"}

# WebSocket connection pool for traffic events
_ws_clients: Set[WebSocket] = set()


# ─── WebSocket broadcast helper ──────────────────────────────────────────────
async def broadcast_traffic_event(event: TrafficEvent):
    """Send traffic controller state to all connected WebSocket clients."""
    payload = json.dumps({
        "type": "traffic_event",
        "state": event.state.value,
        "message": event.message,
        "lane": event.lane,
        "vehicle": event.vehicle,
        "confidence": round(event.confidence, 4),
        "signals": event.signals,
        "extra": event.extra,
        "timestamp": event.timestamp,
    })
    dead = set()
    for ws in _ws_clients:
        try:
            await ws.send_text(payload)
        except Exception:
            dead.add(ws)
    _ws_clients -= dead


# ─── Startup ─────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    global MODEL, DEVICE
    DEVICE = get_device()
    logger.info(f"Using device: {DEVICE}")
    if MODEL_PATH.exists():
        try:
            MODEL = load_model(str(MODEL_PATH), DEVICE)
            logger.info("✅ Model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}", exc_info=True)
    else:
        logger.warning(f"⚠️  No model at {MODEL_PATH}")

    # Register traffic controller callback
    traffic_ctrl.on_event(broadcast_traffic_event)
    # Start normal cycle background task
    asyncio.create_task(traffic_ctrl.start_normal_cycle())
    logger.info("🚦 Traffic controller started")


# ─── Health ───────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "online",
        "model_loaded": MODEL is not None,
        "device": str(DEVICE),
        "traffic_state": traffic_ctrl.state.value,
        "override_active": traffic_ctrl.is_active,
    }


# ─── Traffic state (REST) ─────────────────────────────────────────────────────
@app.get("/traffic_state")
async def get_traffic_state():
    return {
        "state": traffic_ctrl.state.value,
        "is_active": traffic_ctrl.is_active,
        "signals": traffic_ctrl.get_signal_states(),
    }


# ─── Manual emergency trigger (for demo/testing) ──────────────────────────────
@app.post("/trigger_emergency")
async def trigger_emergency(lane: str = "Lane 1", vehicle: str = "ambulance", confidence: float = 0.95):
    """Manually trigger the emergency override — useful for demos."""
    await traffic_ctrl.handle_detection(lane, vehicle, confidence)
    return {"status": "triggered", "lane": lane, "vehicle": vehicle}


# ─── WebSocket for real-time traffic events ───────────────────────────────────
@app.websocket("/ws/traffic")
async def ws_traffic(websocket: WebSocket):
    await websocket.accept()
    _ws_clients.add(websocket)
    logger.info(f"WS client connected — pool: {len(_ws_clients)}")
    # Send current state immediately
    await websocket.send_text(json.dumps({
        "type": "traffic_event",
        "state": traffic_ctrl.state.value,
        "message": "Connected to RAKSHAK traffic controller",
        "signals": traffic_ctrl.get_signal_states(),
        "lane": None, "vehicle": "none", "confidence": 0, "extra": {}, "timestamp": 0,
    }))
    try:
        while True:
            # Keep alive — client can send "ping"
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text('{"type":"pong"}')
    except WebSocketDisconnect:
        pass
    finally:
        _ws_clients.discard(websocket)
        logger.info(f"WS client disconnected — pool: {len(_ws_clients)}")


# ─── Predict ─────────────────────────────────────────────────────────────────
@app.post("/predict_siren")
async def predict_siren(
    file: UploadFile = File(...),
    lane: Optional[str] = Form(default="Lane 1"),
):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file received")

    filename = file.filename or "audio.webm"
    content_type = file.content_type or ""
    suffix = Path(filename).suffix.lower()

    logger.info(f"[{lane}] Received: {filename!r} {content_type!r} {len(raw_bytes)} bytes")

    tmp_raw = tempfile.mktemp(suffix=suffix or ".webm")
    with open(tmp_raw, "wb") as f:
        f.write(raw_bytes)

    wav_path = None
    audio_path = None

    try:
        is_video = (suffix in VIDEO_EXTENSIONS or content_type.startswith("video/"))
        is_audio_needs_conversion = (
            suffix in NEEDS_FFMPEG_AUDIO or
            content_type in ("audio/webm", "audio/ogg", "audio/opus", "audio/aac", "audio/flac")
        )

        if is_video:
            wav_path = extract_audio_from_video(tmp_raw)
            audio_path = wav_path
        elif is_audio_needs_conversion:
            wav_path = convert_to_wav(tmp_raw)
            audio_path = wav_path
        else:
            audio_path = tmp_raw

        features = preprocess_audio(audio_path)
        if features is None:
            raise HTTPException(status_code=400, detail="Could not extract audio features.")

        result = run_inference(features)
        result["lane"] = lane
        logger.info(f"[{lane}] → {result['class']} ({result['confidence']:.3f})")

        # Auto-trigger emergency if siren detected above threshold
        CONF_THRESH = 0.80
        if result["class"] in ("ambulance", "firetruck") and result["confidence"] >= CONF_THRESH:
            asyncio.create_task(
                traffic_ctrl.handle_detection(lane, result["class"], result["confidence"])
            )
            logger.info(f"🚨 Auto-triggering emergency override for {lane}")

        return JSONResponse(result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{lane}] Inference error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Server error: {e}")
    finally:
        for path in [tmp_raw, wav_path]:
            if path and os.path.exists(path):
                try:
                    os.unlink(path)
                except Exception:
                    pass


# ─── Inference ───────────────────────────────────────────────────────────────
def run_inference(features: dict) -> dict:
    MODEL.eval()
    with torch.no_grad():
        mel = torch.FloatTensor(features["mel"]).unsqueeze(0).to(DEVICE)
        if mel.dim() == 3:
            mel = mel.unsqueeze(1)
        aux = features.get("aux")
        if aux is not None:
            aux_t = torch.FloatTensor(aux).unsqueeze(0).to(DEVICE)
            try:
                logits = MODEL(mel, aux_t)
            except TypeError:
                logits = MODEL(mel)
        else:
            logits = MODEL(mel)

        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    name = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"class_{idx}"
    return {
        "class": name,
        "confidence": round(conf, 4),
        "all_probs": {CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs) if i < len(CLASS_NAMES)},
    }


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False, log_level="info")