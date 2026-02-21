/**
 * RAKSHAK v2 — Siren Detection Module
 * Integrates ambulance siren detection into the CCTV monitoring panel.
 * Communicates with the FastAPI backend at /predict_siren.
 */

const SIREN = (() => {

  // ── Config ────────────────────────────────────────────────────────────────
  const API_BASE         = "http://localhost:8000";
  const POLL_INTERVAL_MS = 1500;    // detection poll every 1.5s
  const CONFIDENCE_THRESHOLD = 0.80;
  const GREEN_DURATION_MS = 20000;  // 20 seconds green priority
  const LANES = ["Lane 1", "Lane 2", "Lane 3", "Lane 4"];

  // ── State ─────────────────────────────────────────────────────────────────
  let lanes = LANES.map((name, i) => ({
    name,
    id: `cctv-lane-${i + 1}`,
    state: "red",       // current signal: "red" | "green"
    detection: "idle",  // "idle" | "listening" | "ambulance" | "firetruck"
    confidence: 0,
    greenTimer: null,
    greenCountdown: 0,
    mediaStream: null,
    mediaRecorder: null,
    audioChunks: [],
    fileInput: null,
    polling: false,
  }));

  let activeLaneIdx = 0;   // which CCTV feed is being monitored
  let pollingHandle = null;
  let backendOnline = false;
  let sirenPanelOpen = false;

  // ── Backend health check ──────────────────────────────────────────────────
  async function checkBackend() {
    try {
      const r = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(2000) });
      const j = await r.json();
      backendOnline = j.status === "online";
      updateBackendBadge(backendOnline, j.model_loaded);
    } catch {
      backendOnline = false;
      updateBackendBadge(false, false);
    }
  }

  function updateBackendBadge(online, modelLoaded) {
    const el = document.getElementById("siren-backend-badge");
    if (!el) return;
    if (online && modelLoaded) {
      el.textContent = "● BACKEND ONLINE";
      el.style.color = "var(--green)";
      el.style.borderColor = "var(--green)";
    } else if (online && !modelLoaded) {
      el.textContent = "⚠ MODEL MISSING";
      el.style.color = "var(--amber)";
      el.style.borderColor = "var(--amber)";
    } else {
      el.textContent = "● BACKEND OFFLINE";
      el.style.color = "var(--red)";
      el.style.borderColor = "var(--red)";
    }
  }

  // ── Send audio blob to backend ────────────────────────────────────────────
  async function detectFromBlob(blob, laneIdx) {
    const lane = lanes[laneIdx];
    try {
      const form = new FormData();
      form.append("file", blob, "audio.wav");
      form.append("lane", lane.name);

      const r = await fetch(`${API_BASE}/predict_siren`, {
        method: "POST",
        body: form,
        signal: AbortSignal.timeout(5000),
      });

      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      handlePrediction(laneIdx, data);
    } catch (e) {
      console.warn(`[SIREN] Lane ${laneIdx + 1} detection error:`, e.message);
    }
  }

  // ── Send uploaded audio file to backend ───────────────────────────────────
  async function detectFromFile(file, laneIdx) {
    const lane = lanes[laneIdx];
    lane.detection = "listening";
    updateLaneUI(laneIdx);

    try {
      const form = new FormData();
      form.append("file", file, file.name);
      form.append("lane", lane.name);

      const r = await fetch(`${API_BASE}/predict_siren`, {
        method: "POST",
        body: form,
        signal: AbortSignal.timeout(15000),
      });

      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      handlePrediction(laneIdx, data);
    } catch (e) {
      console.warn(`[SIREN] File detection error:`, e.message);
      lane.detection = "idle";
      updateLaneUI(laneIdx);
    }
  }

  // ── Handle backend prediction result ─────────────────────────────────────
  function handlePrediction(laneIdx, data) {
    const lane = lanes[laneIdx];
    const cls = data.class;
    const conf = data.confidence;

    lane.detection = cls;
    lane.confidence = conf;
    updateLaneUI(laneIdx);

    if ((cls === "ambulance" || cls === "firetruck") && conf >= CONFIDENCE_THRESHOLD) {
      activateGreenCorridor(laneIdx, cls, conf);
    }

    // Log to system log
    const emoji = cls === "ambulance" ? "🚑" : cls === "firetruck" ? "🚒" : "🔇";
    const msg = `${emoji} ${lane.name}: ${cls.toUpperCase()} (${(conf * 100).toFixed(1)}%)`;
    const type = cls !== "background" && conf >= CONFIDENCE_THRESHOLD ? "al" : "hi";
    if (typeof addLog === "function") addLog(msg, type);
  }

  // ── Green corridor activation ─────────────────────────────────────────────
  function activateGreenCorridor(detectedLaneIdx, cls, conf) {
    // Clear any existing green timers
    lanes.forEach((l, i) => {
      if (l.greenTimer) {
        clearInterval(l.greenTimer);
        l.greenTimer = null;
      }
      l.state = i === detectedLaneIdx ? "green" : "red";
      updateLaneSignalUI(i);
    });

    const lane = lanes[detectedLaneIdx];
    lane.greenCountdown = Math.floor(GREEN_DURATION_MS / 1000);

    // Show alert banner
    showSirenAlert(lane.name, cls, conf);

    // Countdown timer
    lane.greenTimer = setInterval(() => {
      lane.greenCountdown--;
      updateLaneTimerUI(detectedLaneIdx);

      if (lane.greenCountdown <= 0) {
        clearInterval(lane.greenTimer);
        lane.greenTimer = null;
        // Restore all signals to red (normal operation)
        lanes.forEach((l, i) => {
          l.state = "red";
          updateLaneSignalUI(i);
        });
        hideSirenAlert();
        if (typeof addLog === "function") addLog(`✅ ${lane.name}: Priority green expired — signals restored`, "ok");
      }
    }, 1000);

    if (typeof addLog === "function") {
      const emoji = cls === "ambulance" ? "🚑" : "🚒";
      addLog(`${emoji} PRIORITY GREEN — ${lane.name} — ${(conf * 100).toFixed(0)}% confidence`, "ok");
    }
  }

  // ── Alert banner ──────────────────────────────────────────────────────────
  function showSirenAlert(laneName, cls, conf) {
    const el = document.getElementById("siren-alert-banner");
    if (!el) return;
    const emoji = cls === "ambulance" ? "🚑" : "🚒";
    const label = cls === "ambulance" ? "Ambulance" : "Fire Truck";
    el.innerHTML = `${emoji} <b>${label} detected in ${laneName}</b> — Priority Green Activated <span style="color:var(--accent)">(${(conf * 100).toFixed(0)}%)</span>`;
    el.style.display = "flex";
    el.classList.add("siren-alert-pulse");
  }

  function hideSirenAlert() {
    const el = document.getElementById("siren-alert-banner");
    if (!el) return;
    el.style.display = "none";
    el.classList.remove("siren-alert-pulse");
  }

  // ── UI update functions ───────────────────────────────────────────────────
  function updateLaneUI(laneIdx) {
    updateLaneSignalUI(laneIdx);
    updateLaneStatusUI(laneIdx);
  }

  function updateLaneSignalUI(laneIdx) {
    const lane = lanes[laneIdx];
    const dot = document.getElementById(`siren-sig-${laneIdx}`);
    if (!dot) return;

    dot.className = "siren-sig-dot";
    if (lane.state === "green") {
      dot.classList.add("sig-green");
    } else {
      dot.classList.add("sig-red");
    }
  }

  function updateLaneStatusUI(laneIdx) {
    const lane = lanes[laneIdx];
    const status = document.getElementById(`siren-status-${laneIdx}`);
    if (!status) return;

    if (lane.detection === "ambulance" && lane.confidence >= CONFIDENCE_THRESHOLD) {
      status.textContent = "🚑 Ambulance!";
      status.style.color = "var(--green)";
    } else if (lane.detection === "firetruck" && lane.confidence >= CONFIDENCE_THRESHOLD) {
      status.textContent = "🚒 Fire Truck!";
      status.style.color = "var(--amber)";
    } else if (lane.detection === "listening") {
      status.textContent = "🎤 Analysing...";
      status.style.color = "var(--accent)";
    } else if (lane.detection === "background") {
      status.textContent = "🔇 Clear";
      status.style.color = "#4a7a90";
    } else {
      status.textContent = "👂 Listening...";
      status.style.color = "#3a6a80";
    }
  }

  function updateLaneTimerUI(laneIdx) {
    const lane = lanes[laneIdx];
    const timer = document.getElementById(`siren-timer-${laneIdx}`);
    if (!timer) return;

    if (lane.greenTimer && lane.greenCountdown > 0) {
      timer.textContent = `${lane.greenCountdown}s`;
      timer.style.color = "var(--green)";
    } else {
      timer.textContent = "";
    }
  }

  // ── Microphone recording per lane ─────────────────────────────────────────
  async function startMicRecording(laneIdx) {
    const lane = lanes[laneIdx];
    if (lane.mediaStream) return; // already recording

    try {
      lane.mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      lane.mediaRecorder = new MediaRecorder(lane.mediaStream);
      lane.audioChunks = [];
      lane.detection = "listening";
      updateLaneUI(laneIdx);

      lane.mediaRecorder.ondataavailable = e => {
        if (e.data.size > 0) lane.audioChunks.push(e.data);
      };

      lane.mediaRecorder.onstop = () => {
        if (lane.audioChunks.length > 0) {
          const blob = new Blob(lane.audioChunks, { type: "audio/webm" });
          lane.audioChunks = [];
          detectFromBlob(blob, laneIdx);
        }
      };

      // Collect 2-second chunks, send to backend
      const collectChunk = () => {
        if (!lane.mediaStream) return;
        if (lane.mediaRecorder.state === "recording") {
          lane.mediaRecorder.stop();
        }
        lane.audioChunks = [];
        lane.mediaRecorder.start();
        setTimeout(() => {
          if (lane.mediaRecorder && lane.mediaRecorder.state === "recording") {
            lane.mediaRecorder.stop();
          }
        }, 2000);
      };

      lane.mediaRecorder.start();
      setTimeout(() => {
        if (lane.mediaRecorder.state === "recording") lane.mediaRecorder.stop();
      }, 2000);

      lane.polling = true;
      pollingHandle = setInterval(collectChunk, POLL_INTERVAL_MS);

      if (typeof addLog === "function") addLog(`🎤 Mic activated for ${lane.name}`, "hi");
    } catch (e) {
      console.error("Mic access denied:", e);
      if (typeof addLog === "function") addLog(`❌ Mic denied for ${lane.name}`, "al");
    }
  }

  function stopMicRecording(laneIdx) {
    const lane = lanes[laneIdx];
    if (lane.mediaRecorder && lane.mediaRecorder.state !== "inactive") {
      lane.mediaRecorder.stop();
    }
    if (lane.mediaStream) {
      lane.mediaStream.getTracks().forEach(t => t.stop());
      lane.mediaStream = null;
    }
    lane.polling = false;
    lane.detection = "idle";
    if (pollingHandle) {
      clearInterval(pollingHandle);
      pollingHandle = null;
    }
    updateLaneUI(laneIdx);
    if (typeof addLog === "function") addLog(`🎤 Mic stopped for ${lane.name}`, "hi");
  }

  // ── File upload trigger ───────────────────────────────────────────────────
  function triggerFileUpload(laneIdx) {
    const input = document.getElementById(`siren-file-${laneIdx}`);
    if (input) input.click();
  }

  function onFileSelected(laneIdx, file) {
    if (!file) return;
    if (typeof addLog === "function") addLog(`📁 ${lanes[laneIdx].name}: Loaded ${file.name}`, "hi");
    detectFromFile(file, laneIdx);
  }

  // ── Panel toggle ──────────────────────────────────────────────────────────
  function togglePanel() {
    const panel = document.getElementById("siren-cctv-panel");
    if (!panel) return;
    sirenPanelOpen = !sirenPanelOpen;
    panel.style.display = sirenPanelOpen ? "flex" : "none";
    const btn = document.getElementById("siren-toggle-btn");
    if (btn) btn.textContent = sirenPanelOpen ? "▲ HIDE SIREN MONITOR" : "▼ SIREN MONITOR";
  }

  // ── Build CCTV panel HTML ─────────────────────────────────────────────────
  function buildPanel() {
    const container = document.getElementById("siren-panel-container");
    if (!container) return;

    container.innerHTML = `
      <!-- Alert Banner -->
      <div id="siren-alert-banner" style="display:none;align-items:center;justify-content:center;gap:10px;
        padding:6px 18px;background:rgba(0,255,136,0.1);border:1px solid var(--green);
        border-radius:3px;font-family:'Orbitron',sans-serif;font-size:0.68rem;letter-spacing:2px;
        color:var(--green);text-align:center;margin-bottom:6px;animation:pgrn 0.8s infinite;">
      </div>

      <!-- Toggle button + badge row -->
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:4px;">
        <button id="siren-toggle-btn" onclick="SIREN.togglePanel()" style="
          background:transparent;border:1px solid var(--accent);color:var(--accent);
          font-family:'Orbitron',sans-serif;font-size:0.52rem;letter-spacing:2px;
          padding:3px 10px;cursor:pointer;border-radius:2px;transition:all 0.3s;">
          ▼ SIREN MONITOR
        </button>
        <div id="siren-backend-badge" style="
          font-family:'Orbitron',sans-serif;font-size:0.52rem;padding:2px 8px;
          border-radius:2px;letter-spacing:1px;border:1px solid #3a6a80;color:#3a6a80;">
          ● CHECKING...
        </div>
      </div>

      <!-- CCTV Lane Cards (hidden by default) -->
      <div id="siren-cctv-panel" style="display:none;flex-direction:column;gap:4px;">
        <div style="font-family:'Orbitron',sans-serif;font-size:0.5rem;letter-spacing:3px;
          color:#3a6a80;margin-bottom:2px;">▸ CCTV SIREN DETECTION — ${LANES.length} LANES</div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;">
          ${LANES.map((name, i) => `
          <div class="siren-lane-card" id="siren-card-${i}" style="
            background:rgba(255,34,68,0.05);border:1px solid rgba(255,34,68,0.2);
            border-radius:3px;padding:6px 8px;transition:all 0.4s;">
            <!-- Header row -->
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:4px;">
              <span style="font-family:'Orbitron',sans-serif;font-size:0.5rem;color:#8ab8c8;letter-spacing:1px;">${name}</span>
              <div style="display:flex;align-items:center;gap:4px;">
                <div id="siren-sig-${i}" class="siren-sig-dot sig-red"></div>
                <span id="siren-timer-${i}" style="font-size:0.55rem;color:var(--green);min-width:24px;text-align:right;"></span>
              </div>
            </div>

            <!-- Video placeholder -->
            <div style="background:#030a0f;border:1px solid var(--border);border-radius:2px;
              height:60px;display:flex;align-items:center;justify-content:center;
              font-size:0.55rem;color:#2a5a70;margin-bottom:4px;position:relative;overflow:hidden;">
              <span style="z-index:1;">📷 CCTV ${name}</span>
              <div style="position:absolute;inset:0;background:repeating-linear-gradient(
                0deg,transparent,transparent 2px,rgba(0,255,231,0.01) 2px,rgba(0,255,231,0.01) 4px);
                pointer-events:none;"></div>
            </div>

            <!-- Status row -->
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:5px;">
              <span id="siren-status-${i}" style="font-size:0.58rem;color:#3a6a80;">👂 Listening...</span>
            </div>

            <!-- Action buttons -->
            <div style="display:flex;gap:3px;">
              <button onclick="SIREN.triggerFileUpload(${i})" style="
                flex:1;padding:2px 0;background:rgba(0,119,255,0.1);border:1px solid rgba(0,119,255,0.3);
                color:#4499ff;font-family:'Share Tech Mono',monospace;font-size:0.5rem;
                cursor:pointer;border-radius:2px;transition:all 0.2s;" title="Upload audio/video file">
                📁 FILE
              </button>
              <button id="siren-mic-btn-${i}" onclick="SIREN.toggleMic(${i})" style="
                flex:1;padding:2px 0;background:rgba(0,255,231,0.08);border:1px solid rgba(0,255,231,0.25);
                color:var(--accent);font-family:'Share Tech Mono',monospace;font-size:0.5rem;
                cursor:pointer;border-radius:2px;transition:all 0.2s;" title="Use microphone">
                🎤 MIC
              </button>
            </div>

            <!-- Hidden file input -->
            <input type="file" id="siren-file-${i}" accept="audio/*,video/*"
              style="display:none" onchange="SIREN.onFileSelected(${i}, this.files[0])">
          </div>
          `).join("")}
        </div>

        <!-- Confidence threshold display -->
        <div style="font-size:0.52rem;color:#2a5a70;text-align:center;margin-top:3px;">
          DETECTION THRESHOLD: ${(CONFIDENCE_THRESHOLD * 100).toFixed(0)}% · GREEN DURATION: ${GREEN_DURATION_MS / 1000}s
        </div>
      </div>
    `;
  }

  // ── Mic toggle ────────────────────────────────────────────────────────────
  function toggleMic(laneIdx) {
    const lane = lanes[laneIdx];
    const btn = document.getElementById(`siren-mic-btn-${laneIdx}`);
    if (lane.mediaStream) {
      stopMicRecording(laneIdx);
      if (btn) {
        btn.textContent = "🎤 MIC";
        btn.style.background = "rgba(0,255,231,0.08)";
        btn.style.color = "var(--accent)";
      }
    } else {
      startMicRecording(laneIdx);
      if (btn) {
        btn.textContent = "⏹ STOP";
        btn.style.background = "rgba(255,34,68,0.15)";
        btn.style.color = "var(--red)";
      }
    }
  }

  // ── Update lane card background when state changes ────────────────────────
  function updateLaneCardStyle(laneIdx) {
    const card = document.getElementById(`siren-card-${laneIdx}`);
    if (!card) return;
    const lane = lanes[laneIdx];
    if (lane.state === "green") {
      card.style.background = "rgba(0,255,136,0.08)";
      card.style.borderColor = "rgba(0,255,136,0.35)";
      card.style.boxShadow = "0 0 12px rgba(0,255,136,0.15)";
    } else {
      card.style.background = "rgba(255,34,68,0.05)";
      card.style.borderColor = "rgba(255,34,68,0.2)";
      card.style.boxShadow = "none";
    }
  }

  // Patch updateLaneSignalUI to also update card style
  const _origUpdateLaneSignalUI = updateLaneSignalUI;
  // (already defined above, mutually called)

  // ── Init ──────────────────────────────────────────────────────────────────
  function init() {
    buildPanel();
    checkBackend();
    setInterval(checkBackend, 10000);

    // Initialize all signal dots
    lanes.forEach((_, i) => {
      updateLaneUI(i);
      updateLaneCardStyle(i);
    });

    if (typeof addLog === "function") {
      addLog("🚨 SIREN DETECTION MODULE LOADED", "ok");
    }
  }

  // Public API
  return {
    init,
    togglePanel,
    toggleMic,
    triggerFileUpload,
    onFileSelected: (laneIdx, file) => onFileSelected(laneIdx, file),
    detectFromFile,
  };
})();

// Auto-init when DOM ready
document.addEventListener("DOMContentLoaded", () => SIREN.init());
