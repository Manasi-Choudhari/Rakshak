"""
RAKSHAK — Audio preprocessing utilities.

Key fix: added convert_to_wav() which converts browser MediaRecorder WebM/Opus
blobs to PCM WAV before librosa tries to load them. librosa cannot reliably
load .webm directly, causing the HTTP 400 "failed to load audio" errors.
"""

import logging
import subprocess
import tempfile
import os
from typing import Optional, Dict

import numpy as np

logger = logging.getLogger("rakshak.audio")

# ─── Constants (must match training) ─────────────────────────────────────────
SAMPLE_RATE = 22050
DURATION    = 4        # seconds
N_MELS      = 128
N_FFT       = 2048
HOP_LENGTH  = 512
FMIN        = 20
FMAX        = 8000
N_MFCC      = 20
MIN_SAMPLES = SAMPLE_RATE // 4   # 0.25 sec minimum — reject pure silence/noise


# ─── Convert any audio format → WAV via ffmpeg ───────────────────────────────
def convert_to_wav(input_path: str) -> str:
    """
    Convert audio file (webm, ogg, opus, m4a, aac, etc.) to 22050 Hz mono WAV.
    Returns path to a new temp WAV file (caller must delete).
    Raises RuntimeError on ffmpeg failure.
    """
    out_path = tempfile.mktemp(suffix=".wav")
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vn",                      # discard any video stream
        "-acodec", "pcm_s16le",     # 16-bit PCM
        "-ar", str(SAMPLE_RATE),    # resample to 22050
        "-ac", "1",                 # mono
        "-af", "aresample=resampler=swr",  # high-quality resampler
        out_path,
        "-loglevel", "warning",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        if result.returncode != 0:
            stderr = result.stderr.decode(errors="replace")
            logger.error(f"ffmpeg convert failed: {stderr}")
            raise RuntimeError(f"ffmpeg convert failed: {stderr[:300]}")
        # Check output is not empty
        if not os.path.exists(out_path) or os.path.getsize(out_path) < 100:
            raise RuntimeError("ffmpeg produced empty output — input may be silent or corrupt")
        return out_path
    except FileNotFoundError:
        raise RuntimeError(
            "ffmpeg not found. Install: sudo apt install ffmpeg  OR  brew install ffmpeg"
        )


# ─── Extract audio stream from video file ────────────────────────────────────
def extract_audio_from_video(video_path: str) -> str:
    """
    Demux audio from a video file (mp4, avi, mov, mkv ...) → WAV.
    Returns path to temp WAV file (caller must delete).
    """
    out_path = tempfile.mktemp(suffix=".wav")
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(SAMPLE_RATE),
        "-ac", "1",
        out_path,
        "-loglevel", "warning",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=120)
        if result.returncode != 0:
            stderr = result.stderr.decode(errors="replace")
            raise RuntimeError(f"ffmpeg video→audio failed: {stderr[:300]}")
        return out_path
    except FileNotFoundError:
        raise RuntimeError("ffmpeg not found. Install: sudo apt install ffmpeg")


# ─── Main preprocessing ───────────────────────────────────────────────────────
def preprocess_audio(audio_path: str) -> Optional[Dict]:
    """
    Load WAV/MP3 file and extract:
      - mel spectrogram  (1, N_MELS, T)  → model input
      - auxiliary features (25-dim)       → optional second input

    Returns None if audio is too short or can't be loaded.
    """
    try:
        import librosa
    except ImportError:
        raise RuntimeError("librosa not installed: pip install librosa")

    # ── Load ────────────────────────────────────────────────────────────────
    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    except Exception as e:
        logger.error(f"librosa.load failed on {audio_path}: {e}")
        # Last-ditch attempt: try reading as raw PCM via soundfile
        try:
            import soundfile as sf
            data, sr = sf.read(audio_path, always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            import librosa.resample
            y = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=SAMPLE_RATE)
        except Exception as e2:
            logger.error(f"soundfile fallback also failed: {e2}")
            return None

    # ── Minimum length guard ─────────────────────────────────────────────────
    if len(y) < MIN_SAMPLES:
        logger.warning(
            f"Audio too short: {len(y)} samples ({len(y)/SAMPLE_RATE:.2f}s) "
            f"< {MIN_SAMPLES/SAMPLE_RATE:.2f}s minimum"
        )
        return None

    # ── Silence check (avoid feeding pure noise) ─────────────────────────────
    rms = np.sqrt(np.mean(y ** 2))
    if rms < 1e-6:
        logger.warning("Audio appears to be silence — skipping")
        return None

    # ── Light trim ───────────────────────────────────────────────────────────
    y, _ = librosa.effects.trim(y, top_db=40)

    # ── Pad / trim to exactly DURATION seconds ────────────────────────────────
    target = SAMPLE_RATE * DURATION
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)), mode="constant")
    else:
        y = y[:target]

    # ── Mel spectrogram ───────────────────────────────────────────────────────
    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE,
        n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH,
        fmin=FMIN, fmax=FMAX,
    )
    mel_db   = librosa.power_to_db(mel, ref=np.max)
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    mel_out  = mel_norm[np.newaxis, :, :].astype(np.float32)   # (1, H, W)

    # ── Auxiliary features ────────────────────────────────────────────────────
    aux = None
    try:
        zcr       = float(librosa.feature.zero_crossing_rate(y).mean())
        rmse      = float(librosa.feature.rms(y=y).mean())
        centroid  = float(librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE).mean())
        bandwidth = float(librosa.feature.spectral_bandwidth(y=y, sr=SAMPLE_RATE).mean())
        rolloff   = float(librosa.feature.spectral_rolloff(y=y, sr=SAMPLE_RATE).mean())
        mfccs     = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC).mean(axis=1)
        aux = np.concatenate([[zcr, rmse, centroid, bandwidth, rolloff], mfccs]).astype(np.float32)
    except Exception as e:
        logger.warning(f"Aux feature extraction failed (non-fatal): {e}")

    return {"mel": mel_out, "aux": aux}