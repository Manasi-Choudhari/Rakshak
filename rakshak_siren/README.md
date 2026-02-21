# RAKSHAK v2 — Ambulance Siren Detection Integration

Real-time siren detection integrated into the RAKSHAK Smart Corridor dashboard.

---

## 📁 Project Structure

```
rakshak_siren/
├── backend/
│   ├── main.py             ← FastAPI server (entry point)
│   ├── model_loader.py     ← Safe PyTorch model loading
│   ├── audio_utils.py      ← Audio preprocessing (matches training pipeline)
│   └── best_siren_model.pt ← YOUR MODEL FILE (place here)
├── frontend/
│   ├── rakshak_v2_siren.html  ← Updated UI (open in browser)
│   └── siren_detection.js     ← Detection module (loaded by HTML)
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Place your model file

```bash
cp /path/to/best_siren_model.pt backend/best_siren_model.pt
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Also install ffmpeg for video audio extraction:

```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html and add to PATH
```

### 3. Start the backend

```bash
cd backend
python main.py
```

The API will be available at: `http://localhost:8000`

Check health: `http://localhost:8000/health`

### 4. Open the frontend

Open `frontend/rakshak_v2_siren.html` in your browser. The original simulation still works exactly as before. The new SIREN MONITOR panel appears at the bottom-left.

---

## 🎯 Using the Siren Detection Panel

**Accessing the panel:**
Click **▼ SIREN MONITOR** in the bottom-left to expand the CCTV detection grid.

**For each of the 4 lanes:**

| Button | Action |
|--------|--------|
| 📁 FILE | Upload an audio (.wav, .mp3) or video (.mp4, .avi, .mov) file |
| 🎤 MIC | Use microphone — records 2-second chunks, sends to backend continuously |

**Signal behavior:**
- When ambulance/firetruck detected with ≥80% confidence:
  - That lane's signal → 🟢 GREEN (glowing)
  - All other lanes → 🔴 RED
  - Alert banner appears: `🚑 Ambulance detected in Lane X – Priority Green Activated`
  - Green stays active for **20 seconds** with countdown timer
  - All signals restore to RED after timeout

---

## 🔌 API Reference

### `GET /health`
Returns backend + model status.

### `POST /predict_siren`
Accepts multipart form with:
- `file` — audio (.wav, .mp3, .ogg) or video (.mp4, .avi, .mov, .webm)
- `lane` — lane identifier string (optional)

Returns:
```json
{
  "class": "ambulance",
  "confidence": 0.97,
  "lane": "Lane 1",
  "all_probs": {
    "ambulance": 0.97,
    "background": 0.02,
    "firetruck": 0.01
  }
}
```

### `WebSocket /ws/siren_stream`
Send:
```json
{"lane": "Lane 1", "audio_b64": "<base64-encoded WAV bytes>"}
```
Receive:
```json
{"class": "ambulance", "confidence": 0.95, "lane": "Lane 1"}
```

---

## 🧪 Testing

### Test with curl (audio file):
```bash
curl -X POST http://localhost:8000/predict_siren \
  -F "file=@sample_siren.wav" \
  -F "lane=Lane 1"
```

### Test with a video file:
```bash
curl -X POST http://localhost:8000/predict_siren \
  -F "file=@road_video.mp4" \
  -F "lane=Lane 2"
```

### Test health endpoint:
```bash
curl http://localhost:8000/health
```

### Test in Python:
```python
import requests

with open("sample_siren.wav", "rb") as f:
    r = requests.post(
        "http://localhost:8000/predict_siren",
        files={"file": ("audio.wav", f, "audio/wav")},
        data={"lane": "Lane 1"}
    )
print(r.json())
```

---

## 🧠 Audio Preprocessing Details

The backend preprocesses audio to exactly match training:

| Parameter | Value |
|-----------|-------|
| Sample rate | 22050 Hz |
| Duration | 4 seconds (padded/trimmed) |
| Mel bins | 128 |
| FFT size | 2048 |
| Hop length | 512 |
| Freq range | 20–8000 Hz |
| Normalization | dB scale, min-max to [0,1] |

Auxiliary features (passed to model if it accepts them):
- Zero Crossing Rate, RMS Energy, Spectral Centroid, Bandwidth, Rolloff
- 20 MFCCs (mean across time)

---

## ⚠️ Troubleshooting

**Model not loading:**
- Ensure `best_siren_model.pt` is in `backend/`
- Check `/health` endpoint for `model_loaded: true`
- If architecture mismatch: the loader tries to infer architecture from state dict. You can manually edit `model_loader.py` to specify your exact architecture.

**`librosa` not found:**
```bash
pip install librosa
```

**`ffmpeg` not found (video support):**
```bash
sudo apt install ffmpeg
```

**CORS errors in browser:**
The backend allows all origins by default. If running from `file://`, use a local HTTP server:
```bash
cd frontend
python -m http.server 3000
# Open: http://localhost:3000/rakshak_v2_siren.html
```

**Class names mismatch:**
If your model was trained with different class order, edit `CLASS_NAMES` in `backend/main.py`:
```python
CLASS_NAMES = ["ambulance", "background", "firetruck"]  # adjust order
```

---

## 🔧 Configuration

Edit `frontend/siren_detection.js` to adjust:
```js
const CONFIDENCE_THRESHOLD = 0.80;   // minimum confidence to trigger green
const GREEN_DURATION_MS    = 20000;  // how long to keep green (ms)
const POLL_INTERVAL_MS     = 1500;   // how often to sample microphone (ms)
```
