"""
ui_renderer.py
──────────────
Handles all on-screen drawing for the Emergency Vehicle Detection System.

Responsibilities:
  • Draw bounding boxes (green = normal, red = emergency)
  • Draw vehicle labels + confidence scores
  • Draw the HUD (FPS, inference time, vehicle count)
  • Draw the traffic-signal indicator (circle + label)
  • Draw the alert banner when an emergency vehicle is present
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

import config
from detector import Detection
from emergency_classifier import EmergencyResult
from signal_controller import SignalController


# ─────────────────────────────────────────────────────────────────────
class UIRenderer:

    # ── public entry-point ────────────────────────────────────────────
    def render(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        results: List[EmergencyResult],
        signal: SignalController,
        fps: float,
        inference_ms: float,
    ) -> np.ndarray:
        """
        Composite all overlays onto *frame* (modified in-place) and
        return it.

        Parameters
        ----------
        frame        : BGR uint8 OpenCV frame
        detections   : list of Detection objects from VehicleDetector
        results      : list of EmergencyResult, parallel to detections
        signal       : current SignalController state
        fps          : display FPS
        inference_ms : model inference time in milliseconds
        """
        out = frame.copy()

        any_emergency = any(r.is_emergency for r in results)

        # ── per-vehicle overlays ──────────────────────────────────────
        for det, res in zip(detections, results):
            self._draw_box(out, det, res)
            self._draw_label(out, det, res)

        # ── HUD (top-left) ────────────────────────────────────────────
        self._draw_hud(out, fps, inference_ms, len(detections))

        # ── signal indicator (top-right) ──────────────────────────────
        self._draw_signal(out, signal)

        # ── alert banner (bottom) ─────────────────────────────────────
        if any_emergency:
            self._draw_alert(out)

        return out

    # ── bounding box ──────────────────────────────────────────────────
    @staticmethod
    def _draw_box(frame: np.ndarray, det: Detection, res: EmergencyResult) -> None:
        x1, y1, x2, y2 = det.box_px
        colour    = config.COLOR_EMERGENCY_BOX if res.is_emergency else config.COLOR_NORMAL_BOX
        thickness = 3 if res.is_emergency else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)

    # ── vehicle label ─────────────────────────────────────────────────
    @staticmethod
    def _draw_label(frame: np.ndarray, det: Detection, res: EmergencyResult) -> None:
        x1, y1, x2, y2 = det.box_px

        if res.is_emergency:
            vehicle_name = res.vehicle_type.replace("_", " ").title()
            main_text = f"{vehicle_name} [{det.score:.0%}]"
        elif getattr(det, "emergency_hint", None):
            main_text = f"Vehicle [{det.score:.0%}]"
        else:
            main_text = f"{det.label.title()} [{det.score:.0%}]"

        colour = config.COLOR_EMERGENCY_BOX if res.is_emergency else config.COLOR_NORMAL_BOX

        # ── main label above the box ──────────────────────────────────
        label_y = max(y1 - 6, 14)
        for txt, col, thick in [
            (main_text, (0, 0, 0),  config.FONT_THICKNESS + 2),   # outline
            (main_text, colour,     config.FONT_THICKNESS),        # fill
        ]:
            cv2.putText(frame, txt, (x1, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        config.FONT_SCALE + 0.05,
                        col, thick, cv2.LINE_AA)

        # ── feature debug scores inside the box ───────────────────────
        if res.features:
            ocr_hit = res.features.get("ocr", "none") not in ("none", "")

            if ocr_hit:
                # OCR override – show what keyword was matched
                ocr_text = f"OCR: {res.features.get('ocr','')}"
                cv2.putText(frame, ocr_text, (x1 + 3, y1 + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(frame, ocr_text, (x1 + 3, y1 + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (0, 255, 255), 1, cv2.LINE_AA)
            else:
                # Colour feature line 1: near-white, orange, red, edge
                line1 = (
                    f"W:{res.features.get('near_white',0):.2f} "
                    f"O:{res.features.get('orange',0):.2f} "
                    f"R:{res.features.get('red',0):.2f} "
                    f"E:{res.features.get('edge',0):.2f}"
                )
                score_y = y1 + 14
                if score_y < y2 - 4:
                    cv2.putText(frame, line1, (x1 + 3, score_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                                (0, 0, 0), 2, cv2.LINE_AA)
                    cv2.putText(frame, line1, (x1 + 3, score_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                                (220, 220, 220), 1, cv2.LINE_AA)

                # Classifier score line
                sc_text = (
                    f"amb:{res.features.get('amb_score',0):.2f} "
                    f"ft:{res.features.get('ft_score',0):.2f}"
                )
                sc_y = score_y + 14
                if sc_y < y2 - 4:
                    cv2.putText(frame, sc_text, (x1 + 3, sc_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                                (0, 0, 0), 2, cv2.LINE_AA)
                    cv2.putText(frame, sc_text, (x1 + 3, sc_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                                (180, 255, 180) if res.is_emergency else (200, 200, 200),
                                1, cv2.LINE_AA)

    # ── HUD ───────────────────────────────────────────────────────────
    @staticmethod
    def _draw_hud(
        frame: np.ndarray,
        fps: float,
        inference_ms: float,
        vehicle_count: int,
    ) -> None:
        lines = [
            f"FPS: {fps:.1f}",
            f"Inference: {inference_ms:.1f} ms",
            f"Vehicles: {vehicle_count}",
        ]
        panel_w, line_h = 200, 22
        panel_h = len(lines) * line_h + 10

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h),
                      config.COLOR_OVERLAY_BG, -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        for i, line in enumerate(lines):
            y = 8 + (i + 1) * line_h
            cv2.putText(frame, line, (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        config.FONT_SCALE,
                        config.COLOR_TEXT,
                        config.FONT_THICKNESS,
                        cv2.LINE_AA)

    # ── signal indicator ──────────────────────────────────────────────
    @staticmethod
    def _draw_signal(frame: np.ndarray, signal: SignalController) -> None:
        h, w = frame.shape[:2]
        r     = config.SIGNAL_CIRCLE_RADIUS
        pos   = getattr(config, "SIGNAL_POSITION", "top-right").lower()

        margin_x = r + 18
        if "left" in pos:
            cx = margin_x
        else:
            cx = w - margin_x

        if "bottom" in pos:
            cy = h - r - 80  # stay clear of the bottom alert banner (42px) and label
        elif "left" in pos:
            cy = r + 96      # stay clear of top-left HUD (~76px tall)
        else:
            cy = r + 18

        is_green = signal.is_green
        colour   = config.COLOR_GREEN_SIGNAL if is_green else config.COLOR_RED_SIGNAL
        label    = "GREEN" if is_green else "RED"

        # Background panel
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (cx - r - 12, cy - r - 12),
                      (cx + r + 12, cy + r + 30),
                      config.COLOR_OVERLAY_BG, -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Circle
        cv2.circle(frame, (cx, cy), r, colour, -1)
        cv2.circle(frame, (cx, cy), r, (200, 200, 200), 2)   # thin border

        # Label below circle
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        tx = cx - text_size[0] // 2
        ty = cy + r + 18
        cv2.putText(frame, label, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    config.COLOR_TEXT, 1, cv2.LINE_AA)

        # Countdown seconds remaining (GREEN only)
        if is_green:
            secs = signal.time_remaining()
            cnt  = f"{secs:.1f}s"
            ts, _ = cv2.getTextSize(cnt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.putText(frame, cnt,
                        (cx - ts[0] // 2, cy + r + 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (180, 255, 180), 1, cv2.LINE_AA)

    # ── alert banner ──────────────────────────────────────────────────
    @staticmethod
    def _draw_alert(frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        banner_h = 42

        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (0, h - banner_h),
                      (w, h),
                      config.COLOR_ALERT_BG, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        text      = config.ALERT_TEXT
        font      = cv2.FONT_HERSHEY_DUPLEX
        scale     = config.ALERT_FONT_SCALE
        thickness = config.ALERT_THICKNESS

        ts, baseline = cv2.getTextSize(text, font, scale, thickness)
        tx = (w - ts[0]) // 2
        ty = h - banner_h + (banner_h + ts[1]) // 2 - baseline

        # Shadow
        cv2.putText(frame, text, (tx + 2, ty + 2),
                    font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        # Text
        cv2.putText(frame, text, (tx, ty),
                    font, scale, (0, 220, 255), thickness, cv2.LINE_AA)
