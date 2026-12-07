"""
signal_controller.py
────────────────────
Simulates a traffic signal that switches from RED → GREEN when an
emergency vehicle is detected, and automatically reverts to RED after
GREEN_DURATION_SECONDS seconds.

Supports both live streams (defaulting to time.monotonic()) and
pre-recorded video files (passing explicit video-time seconds via *now*).

Usage:
    sc = SignalController()
    sc.trigger()          # or sc.trigger(now=video_time_s)
    state = sc.state      # "RED" | "GREEN"
    sc.tick()             # or sc.tick(now=video_time_s)
"""

from __future__ import annotations

import time
from typing import Optional

import config


# ─────────────────────────────────────────────────────────────────────
class SignalController:
    """
    Finite-state machine:
        RED  ──[trigger()]──►  GREEN
        GREEN ──[timeout]──►  RED
    """

    # States
    RED   = "RED"
    GREEN = "GREEN"

    def __init__(self) -> None:
        self._state              : str   = self.RED
        self._green_start_ts     : float = 0.0   # clock seconds when GREEN began
        self._current_ts         : float = 0.0   # last external timestamp (if any)
        self._use_external_clock : bool  = False

    def _now(self, now: Optional[float] = None) -> float:
        """Return explicit timestamp if provided, last external clock, or monotonic time."""
        if now is not None:
            self._use_external_clock = True
            self._current_ts = float(now)
            return self._current_ts
        if self._use_external_clock:
            return self._current_ts
        return time.monotonic()

    # ── public API ────────────────────────────────────────────────────
    @property
    def state(self) -> str:
        return self._state

    @property
    def is_green(self) -> bool:
        return self._state == self.GREEN

    def trigger(self, now: Optional[float] = None) -> None:
        """Switch signal to GREEN (or restart the GREEN timer)."""
        self._state          = self.GREEN
        self._green_start_ts = self._now(now)

    def tick(self, now: Optional[float] = None) -> None:
        """
        Must be called once per displayed frame.
        Checks whether the GREEN phase has expired and reverts to RED.
        """
        ts = self._now(now)
        if self._state == self.GREEN:
            elapsed = ts - self._green_start_ts
            if elapsed >= config.GREEN_DURATION_SECONDS:
                self._state = self.RED

    def time_remaining(self, now: Optional[float] = None) -> float:
        """
        Seconds remaining in GREEN phase (0.0 if already RED).
        """
        if self._state == self.RED:
            return 0.0
        elapsed = self._now(now) - self._green_start_ts
        return max(0.0, config.GREEN_DURATION_SECONDS - elapsed)
