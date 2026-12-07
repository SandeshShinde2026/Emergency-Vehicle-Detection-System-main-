"""
main.py
───────
Emergency Vehicle Detection System – MVP
Entry point.

Usage
─────
  # Webcam (default)
  python main.py

  # Video file
  python main.py --source path/to/video.mp4

  # Specific webcam index
  python main.py --source 1

  # Save output to file
  python main.py --source video.mp4 --output result.avi

  # Show window (default true); disable for headless testing
  python main.py --no-display --output result.avi
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from typing import Tuple

import cv2
import numpy as np

import config
from detector import VehicleDetector
from emergency_classifier import EmergencyClassifier
from signal_controller import SignalController
from ui_renderer import UIRenderer


# ─────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Emergency Vehicle Detection System – MVP"
    )
    parser.add_argument(
        "--source", default="0",
        help="Video source: webcam index (int) or path to video file. Default: 0"
    )
    parser.add_argument(
        "--output", default=None,
        help="Optional path to save annotated output video (e.g. output.avi)."
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Disable GUI window (useful for headless/server mode)."
    )
    parser.add_argument(
        "--confidence", type=float, default=None,
        help=f"Override detection confidence threshold (default: {config.CONFIDENCE_THRESHOLD})."
    )
    parser.add_argument(
        "--backend", choices=("ssd", "yolo"), default=None,
        help=f"Detector backend: 'ssd' or 'yolo' (default: {config.DETECTOR_BACKEND})."
    )
    parser.add_argument(
        "--model", default=None,
        help="Optional path to custom SavedModel dir (ssd) or .pt weights (yolo)."
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────
def open_source(source_arg: str) -> Tuple[cv2.VideoCapture, bool]:
    """
    Resolve the --source argument to (cv2.VideoCapture, is_live).
    Accepts int index (webcam) or string path (file / RTSP URL).
    """
    try:
        idx = int(source_arg)
        cap = cv2.VideoCapture(idx)
        is_live = True
        print(f"[main] Opening webcam index: {idx}")
    except ValueError:
        cap = cv2.VideoCapture(source_arg)
        is_live = source_arg.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
        kind = "live stream" if is_live else "video file"
        print(f"[main] Opening {kind}: {source_arg}")

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source_arg}")
        sys.exit(1)

    return cap, is_live


# ─────────────────────────────────────────────────────────────────────
def create_writer(
    cap: cv2.VideoCapture,
    output_path: str,
) -> cv2.VideoWriter:
    """Create a VideoWriter matching the source resolution."""
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    print(f"[main] Writing output to: {output_path}  ({w}x{h} @ {fps:.1f} fps)")
    return writer


# ─────────────────────────────────────────────────────────────────────
def run(args: argparse.Namespace) -> None:
    # ── optional config overrides ─────────────────────────────────────
    if args.confidence is not None:
        config.CONFIDENCE_THRESHOLD = args.confidence
        print(f"[main] Confidence threshold set to {args.confidence}")

    # ── initialise components ─────────────────────────────────────────
    print("[main] Initialising components …")
    detector   = VehicleDetector(backend=args.backend, model_path=args.model)
    classifier = EmergencyClassifier()
    signal     = SignalController()
    renderer   = UIRenderer()

    # ── open video source ─────────────────────────────────────────────
    cap, is_live = open_source(args.source)
    writer       = create_writer(cap, args.output) if args.output else None
    source_fps   = cap.get(cv2.CAP_PROP_FPS) or float(config.TARGET_FPS)
    if source_fps <= 0:
        source_fps = float(config.TARGET_FPS) or 30.0

    # ── FPS measurement (rolling 30-frame window) ─────────────────────
    ts_window: deque = deque(maxlen=30)

    display = not args.no_display
    paused  = False
    frame_idx = 0
    print("[main] Starting detection loop …  (press Q to quit, SPACE to pause)")

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("[main] End of video stream.")
                    break

                t_frame_start = time.perf_counter()
                stream_time = None if is_live else (frame_idx / source_fps)
                frame_idx += 1

                # ── detection ─────────────────────────────────────────
                detections, inf_time = detector.detect(frame)
                inf_ms = inf_time * 1000.0

                # ── emergency classification ──────────────────────────
                classifier.begin_frame()
                results = [classifier.classify(frame, det) for det in detections]

                # ── signal control ────────────────────────────────────
                any_emergency = any(r.is_emergency for r in results)
                if any_emergency:
                    signal.trigger(now=stream_time)
                signal.tick(now=stream_time)

                # ── console log (emergency only) ──────────────────────
                for det, res in zip(detections, results):
                    if res.is_emergency:
                        print(
                            f"  [ALERT] {res.vehicle_type.upper()} detected "
                            f"(score={res.score:.2f}, "
                            f"det_conf={det.score:.2f})"
                        )

                # ── FPS calculation ───────────────────────────────────
                ts_window.append(time.perf_counter())
                if len(ts_window) >= 2:
                    fps = (len(ts_window) - 1) / (ts_window[-1] - ts_window[0])
                else:
                    fps = 0.0

                # ── render ────────────────────────────────────────────
                annotated = renderer.render(
                    frame=frame,
                    detections=detections,
                    results=results,
                    signal=signal,
                    fps=fps,
                    inference_ms=inf_ms,
                )

                # ── write to file ─────────────────────────────────────
                if writer is not None:
                    writer.write(annotated)

                frame_elapsed = time.perf_counter() - t_frame_start
            else:
                frame_elapsed = 0.0

            # ── display & TARGET_FPS pacing ───────────────────────────
            if display:
                cv2.imshow(config.WINDOW_TITLE, annotated)
                target_fps = getattr(config, "TARGET_FPS", 30)
                if paused or target_fps <= 0:
                    wait_ms = 30 if paused else 1
                else:
                    budget_s = 1.0 / target_fps
                    wait_ms = max(1, int((budget_s - frame_elapsed) * 1000))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key == ord("q") or key == 27:   # Q or ESC
                    print("[main] User quit.")
                    break
                if key == ord(" "):                # SPACE pause/resume
                    paused = not paused
                    print(f"[main] {'Paused' if paused else 'Resumed'}.")

    except KeyboardInterrupt:
        print("\n[main] Interrupted by user.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        print("[main] Resources released. Goodbye!")


# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run(parse_args())
