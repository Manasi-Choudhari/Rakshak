"""
RAKSHAK — Emergency Traffic Controller Module
============================================
State machine for ambulance-priority divider-crossing logic.

States:
  NORMAL_TRAFFIC → AMBULANCE_DETECTED → EMERGENCY_OVERRIDE_ACTIVE
  → AMBULANCE_PASSING_DIVIDER → AMBULANCE_CLEARED → RETURN_TO_NORMAL

Author: RAKSHAK System
"""

import asyncio
import time
import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Callable, Awaitable

logger = logging.getLogger("rakshak.traffic")


# ─── State Machine ──────────────────────────────────────────────────────────

class TrafficState(str, Enum):
    NORMAL_TRAFFIC            = "NORMAL_TRAFFIC"
    AMBULANCE_DETECTED        = "AMBULANCE_DETECTED"
    EMERGENCY_OVERRIDE_ACTIVE = "EMERGENCY_OVERRIDE_ACTIVE"
    AMBULANCE_PASSING_DIVIDER = "AMBULANCE_PASSING_DIVIDER"
    AMBULANCE_CLEARED         = "AMBULANCE_CLEARED"
    RETURN_TO_NORMAL          = "RETURN_TO_NORMAL"


# ─── Signal identifiers ──────────────────────────────────────────────────────

CHOWK_SIGNALS = [
    {"id": "N",  "name": "North Approach",      "direction": "north"},
    {"id": "S",  "name": "South Approach",      "direction": "south"},
    {"id": "E",  "name": "East Approach",       "direction": "east"},
    {"id": "W",  "name": "West Approach",       "direction": "west"},
    {"id": "DP", "name": "Divider Pass Lane",   "direction": "divider"},
    {"id": "PX", "name": "Pedestrian Crossing", "direction": "pedestrian"},
]

# ─── Configurable durations (seconds) ────────────────────────────────────────

class OverrideConfig:
    DETECTION_HOLD_SEC    = 2.0   # pause after detection before override
    OVERRIDE_RAMP_SEC     = 1.5   # time to flip all signals red
    DIVIDER_CROSS_SEC     = 6.0   # ambulance crosses divider opening
    CLEAR_HOLD_SEC        = 3.0   # hold after ambulance clears chowk
    RETURN_RAMP_SEC       = 4.0   # gradual return to normal cycle
    CYCLE_GREEN_SEC       = 25    # normal green duration per phase


# ─── Event payload dataclass ─────────────────────────────────────────────────

@dataclass
class TrafficEvent:
    state:      TrafficState
    timestamp:  float = field(default_factory=time.time)
    lane:       Optional[str] = None
    vehicle:    str = "ambulance"
    confidence: float = 0.0
    signals:    dict = field(default_factory=dict)    # signal_id → "red"|"green"|"amber"
    message:    str = ""
    extra:      dict = field(default_factory=dict)


# ─── Controller ──────────────────────────────────────────────────────────────

class EmergencyTrafficController:
    """
    Manages a single chowk emergency override sequence.
    Call handle_detection() when siren is detected.
    Subscribe via on_event() to receive state transitions.
    """

    def __init__(self, cfg: OverrideConfig = None):
        self.cfg      = cfg or OverrideConfig()
        self._state   = TrafficState.NORMAL_TRAFFIC
        self._lock    = asyncio.Lock()
        self._active  = False
        self._callbacks: list[Callable[[TrafficEvent], Awaitable[None]]] = []
        self._normal_cycle_task: Optional[asyncio.Task] = None
        self._override_task:     Optional[asyncio.Task] = None
        # Normal signal cycle state
        self._normal_signals = {s["id"]: "red" for s in CHOWK_SIGNALS}
        self._normal_signals["N"] = "green"  # start with north green
        self._cycle_phase = 0
        logger.info("EmergencyTrafficController initialised")

    # ── Public API ────────────────────────────────────────────────────────────

    def on_event(self, callback: Callable[[TrafficEvent], Awaitable[None]]):
        """Register an async callback for state change events."""
        self._callbacks.append(callback)

    async def start_normal_cycle(self):
        """Start the normal traffic signal cycle. Call once at boot."""
        if self._normal_cycle_task and not self._normal_cycle_task.done():
            return
        self._normal_cycle_task = asyncio.create_task(self._run_normal_cycle())
        logger.info("Normal traffic cycle started")

    async def handle_detection(self, lane: str, vehicle: str, confidence: float):
        """
        Called when siren is detected above threshold.
        Starts the full emergency override sequence.
        """
        async with self._lock:
            if self._active:
                logger.info(f"Override already active — ignoring new detection from {lane}")
                return
            self._active = True

        logger.info(f"🚨 Emergency detected: {vehicle} in {lane} ({confidence:.2%})")
        # Cancel any running override task
        if self._override_task and not self._override_task.done():
            self._override_task.cancel()
        self._override_task = asyncio.create_task(
            self._run_override_sequence(lane, vehicle, confidence)
        )

    @property
    def state(self) -> TrafficState:
        return self._state

    @property
    def is_active(self) -> bool:
        return self._active

    def get_signal_states(self) -> dict:
        return dict(self._normal_signals)

    # ── Override sequence ────────────────────────────────────────────────────

    async def _run_override_sequence(self, lane: str, vehicle: str, conf: float):
        cfg = self.cfg
        try:
            # ─ 1. AMBULANCE_DETECTED ─────────────────────────────────────────
            await self._transition(
                TrafficState.AMBULANCE_DETECTED,
                lane=lane, vehicle=vehicle, confidence=conf,
                signals=dict(self._normal_signals),
                message=f"Siren detected in {lane} — confidence {conf:.0%}. Preparing override."
            )
            await asyncio.sleep(cfg.DETECTION_HOLD_SEC)

            # ─ 2. EMERGENCY_OVERRIDE_ACTIVE ──────────────────────────────────
            # All signals → RED immediately. Divider pass lane stays amber briefly.
            override_signals = {s["id"]: "red" for s in CHOWK_SIGNALS}
            override_signals["DP"] = "amber"    # divider pass opens soon
            override_signals["PX"] = "red"      # pedestrians stopped

            await self._transition(
                TrafficState.EMERGENCY_OVERRIDE_ACTIVE,
                lane=lane, vehicle=vehicle, confidence=conf,
                signals=override_signals,
                message="ALL SIGNALS RED — Emergency override active. Divider pass clearing."
            )
            await asyncio.sleep(cfg.OVERRIDE_RAMP_SEC)

            # ─ 3. AMBULANCE_PASSING_DIVIDER ──────────────────────────────────
            divider_signals = dict(override_signals)
            divider_signals["DP"] = "green"    # divider pass lane fully open

            await self._transition(
                TrafficState.AMBULANCE_PASSING_DIVIDER,
                lane=lane, vehicle=vehicle, confidence=conf,
                signals=divider_signals,
                message="Divider pass OPEN — Ambulance crossing to opposite lane.",
                extra={"divider_open": True, "crossing_duration": cfg.DIVIDER_CROSS_SEC}
            )
            await asyncio.sleep(cfg.DIVIDER_CROSS_SEC)

            # ─ 4. AMBULANCE_CLEARED ──────────────────────────────────────────
            cleared_signals = {s["id"]: "red" for s in CHOWK_SIGNALS}
            await self._transition(
                TrafficState.AMBULANCE_CLEARED,
                lane=lane, vehicle=vehicle, confidence=conf,
                signals=cleared_signals,
                message="Ambulance cleared chowk. Holding all red — resuming in 3s."
            )
            await asyncio.sleep(cfg.CLEAR_HOLD_SEC)

            # ─ 5. RETURN_TO_NORMAL ───────────────────────────────────────────
            await self._transition(
                TrafficState.RETURN_TO_NORMAL,
                lane=lane, vehicle=vehicle, confidence=conf,
                signals=cleared_signals,
                message="Returning to normal signal cycle.",
                extra={"ramp_sec": cfg.RETURN_RAMP_SEC}
            )
            await asyncio.sleep(cfg.RETURN_RAMP_SEC)

            # ─ 6. Back to NORMAL_TRAFFIC ─────────────────────────────────────
            self._normal_signals = {s["id"]: "red" for s in CHOWK_SIGNALS}
            self._normal_signals["N"] = "green"
            await self._transition(
                TrafficState.NORMAL_TRAFFIC,
                signals=dict(self._normal_signals),
                message="Normal traffic cycle resumed."
            )

        except asyncio.CancelledError:
            logger.warning("Override sequence cancelled")
        finally:
            self._active = False

    # ── Normal cycle ─────────────────────────────────────────────────────────

    CYCLE_PHASES = [
        # (direction_ids_green)
        (["N", "S"],),
        (["E", "W"],),
        (["N"],),
        (["S"],),
    ]

    async def _run_normal_cycle(self):
        phases = [["N", "S"], ["E", "W"], ["N"], ["S"]]
        phase_idx = 0
        while True:
            if self._active:
                await asyncio.sleep(1)
                continue
            green_dirs = phases[phase_idx % len(phases)]
            self._normal_signals = {s["id"]: "red" for s in CHOWK_SIGNALS}
            for d in green_dirs:
                self._normal_signals[d] = "green"
            self._normal_signals["PX"] = "amber"
            # Emit to let frontend know (only if not overriding)
            if not self._active and self._state == TrafficState.NORMAL_TRAFFIC:
                await self._emit(TrafficEvent(
                    state=TrafficState.NORMAL_TRAFFIC,
                    signals=dict(self._normal_signals),
                    message=f"Normal cycle phase {phase_idx % len(phases) + 1}/{len(phases)}"
                ))
            await asyncio.sleep(self.cfg.CYCLE_GREEN_SEC)
            phase_idx += 1

    # ── Helpers ───────────────────────────────────────────────────────────────

    async def _transition(self, new_state: TrafficState, **kwargs):
        self._state = new_state
        event = TrafficEvent(state=new_state, **kwargs)
        logger.info(f"→ {new_state.value}: {event.message}")
        await self._emit(event)

    async def _emit(self, event: TrafficEvent):
        for cb in self._callbacks:
            try:
                await cb(event)
            except Exception as e:
                logger.error(f"Event callback error: {e}")


# ─── Singleton for import ────────────────────────────────────────────────────
controller = EmergencyTrafficController()
