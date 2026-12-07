"""
detector.py
──────────
Loads SSD MobileNetV2 (TF Hub / local SavedModel) and runs inference
on a single BGR OpenCV frame.

Returns a list of Detection namedtuples:
    Detection(class_id, label, score, box)
    box = (y1, x1, y2, x2)  – normalised [0, 1]
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config


# ─────────────────────────────────────────────────────────────────────
@dataclass
class Detection:
    class_id: int
    label: str
    score: float
    box: tuple          # (y1, x1, y2, x2) normalised [0..1]
    box_px: tuple       # (x1, y1, x2, y2) in pixels on original frame
    emergency_hint: Optional[str] = None  # direct class from custom YOLO model
    from_multiclass_detector: bool = False  # True when model includes normal vehicle classes


# ─────────────────────────────────────────────────────────────────────
class VehicleDetector:
    """
    Wraps vehicle detection inference.

    Supports:
      - "ssd":  COCO-trained SSD MobileNetV2 (TF Hub / local SavedModel)
      - "yolo": Fine-tuned Ultralytics YOLO model (e.g. emergency_yolo.pt)
    """

    _YOLO_VEHICLE_NAMES = {
        "bicycle", "car", "motorcycle", "bus", "truck", "van",
        "ambulance", "fire_truck", "firetruck", "fire truck",
    }

    def __init__(
        self,
        backend: Optional[str] = None,
        model_path: Optional[str] = None,
    ) -> None:
        self.backend = (backend or getattr(config, "DETECTOR_BACKEND", "ssd")).lower()
        self.model_path = model_path
        self._model = self._load_model()
        print(f"[Detector] Model ready (backend={self.backend}).")

    # ── loading ───────────────────────────────────────────────────────
    def _load_model(self):
        if self.backend == "yolo":
            return self._load_yolo_model()
        if self.backend != "ssd":
            raise ValueError(f"Unsupported detector backend: {self.backend!r}. Use 'ssd' or 'yolo'.")

        import tensorflow as tf

        local_path = self.model_path or config.SAVED_MODEL_PATH
        if os.path.isdir(local_path):
            print(f"[Detector] Loading cached model from {local_path} …")
            model = tf.saved_model.load(local_path)
        else:
            try:
                import tensorflow_hub as hub
            except ModuleNotFoundError as exc:
                if exc.name == "pkg_resources":
                    raise ImportError(
                        "tensorflow_hub requires 'pkg_resources' (from setuptools<72). "
                        "Run: pip install 'setuptools<72'"
                    ) from exc
                raise
            print("[Detector] Downloading SSD MobileNetV2 from TF Hub …")
            model = hub.load(config.TF_HUB_MODEL_URL)
            print(f"[Detector] Saving model to {local_path} …")
            os.makedirs(config.MODELS_DIR, exist_ok=True)
            tf.saved_model.save(model, local_path)
            print("[Detector] Model saved.")
        return model

    def _load_yolo_model(self):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "YOLO backend requires 'ultralytics'. Install it with: pip install ultralytics"
            ) from exc

        weights_path = self.model_path or getattr(config, "YOLO_MODEL_PATH", "")
        if not weights_path or not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"YOLO weights not found at '{weights_path}'. "
                "Train a model with train_yolo.py or pass --model path/to/best.pt."
            )
        print(f"[Detector] Loading YOLO weights from {weights_path} …")
        return YOLO(weights_path)

    # ── inference ─────────────────────────────────────────────────────
    def detect(self, frame_bgr: np.ndarray) -> Tuple[List[Detection], float]:
        """
        Run inference on a single BGR frame (numpy uint8 HxWx3).
        """
        if self.backend == "yolo":
            return self._detect_yolo(frame_bgr)
        return self._detect_ssd(frame_bgr)

    def _detect_ssd(self, frame_bgr: np.ndarray) -> Tuple[List[Detection], float]:
        import tensorflow as tf

        h, w = frame_bgr.shape[:2]

        # Convert BGR → RGB, resize to configured model input size, add batch dim
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if config.INPUT_SIZE and (w, h) != tuple(config.INPUT_SIZE):
            rgb = cv2.resize(rgb, tuple(config.INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        tensor = tf.expand_dims(tf.cast(rgb, tf.uint8), 0)

        t0 = time.perf_counter()
        result = self._model(tensor)
        t1 = time.perf_counter()

        # Unpack outputs
        boxes      = result["detection_boxes"].numpy()[0]        # (N,4)
        class_ids  = result["detection_classes"].numpy()[0]      # (N,)
        scores     = result["detection_scores"].numpy()[0]       # (N,)

        detections: List[Detection] = []

        for i in range(len(scores)):
            score    = float(scores[i])
            class_id = int(class_ids[i])

            if score < config.CONFIDENCE_THRESHOLD:
                break  # results are sorted by score descending

            # Only keep vehicle classes
            if class_id not in config.VEHICLE_CLASS_IDS:
                continue

            y1_n, x1_n, y2_n, x2_n = boxes[i]    # normalised

            # Pixel coordinates (clamped to original frame dimensions)
            x1 = max(0, int(x1_n * w))
            y1 = max(0, int(y1_n * h))
            x2 = min(w - 1, int(x2_n * w))
            y2 = min(h - 1, int(y2_n * h))

            label = config.COCO_LABELS.get(class_id, f"class_{class_id}")

            detections.append(Detection(
                class_id = class_id,
                label    = label,
                score    = score,
                box      = (y1_n, x1_n, y2_n, x2_n),
                box_px   = (x1, y1, x2, y2),
            ))

        detections = _apply_nms(detections, config.NMS_IOU_THRESHOLD)
        return detections, (t1 - t0)

    def _detect_yolo(self, frame_bgr: np.ndarray) -> Tuple[List[Detection], float]:
        h, w = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        results = self._model.predict(
            frame_bgr,
            conf=config.CONFIDENCE_THRESHOLD,
            iou=config.NMS_IOU_THRESHOLD,
            verbose=False,
        )
        t1 = time.perf_counter()

        detections: List[Detection] = []
        if not results:
            return detections, (t1 - t0)

        res = results[0]
        names = getattr(res, "names", None) or getattr(self._model, "names", {})
        emergency_map = getattr(config, "YOLO_EMERGENCY_CLASSES", {})
        has_normal_classes = any(
            str(n).strip().lower() in {"car", "truck", "bus", "motorcycle"}
            for n in (names.values() if isinstance(names, dict) else names)
        )

        for box in res.boxes:
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            raw_label = str(names.get(cls_id, f"class_{cls_id}"))
            norm_label = raw_label.strip().lower()

            emergency_hint = emergency_map.get(norm_label)
            if emergency_hint is None and norm_label not in self._YOLO_VEHICLE_NAMES:
                continue

            x1_f, y1_f, x2_f, y2_f = [float(v) for v in box.xyxy[0]]
            x1 = max(0, int(x1_f))
            y1 = max(0, int(y1_f))
            x2 = min(w - 1, int(x2_f))
            y2 = min(h - 1, int(y2_f))

            detections.append(Detection(
                class_id                 = cls_id,
                label                    = raw_label,
                score                    = score,
                box                      = (y1 / max(h, 1), x1 / max(w, 1), y2 / max(h, 1), x2 / max(w, 1)),
                box_px                   = (x1, y1, x2, y2),
                emergency_hint           = emergency_hint,
                from_multiclass_detector = has_normal_classes,
            ))

        detections = _apply_nms(detections, config.NMS_IOU_THRESHOLD)
        return detections, (t1 - t0)


# ─────────────────────────────────────────────────────────────────────
def _box_iou_px(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute IoU between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _apply_nms(detections: List[Detection], iou_threshold: float) -> List[Detection]:
    """Suppress overlapping vehicle boxes across classes by descending score."""
    if len(detections) <= 1 or iou_threshold <= 0.0 or iou_threshold >= 1.0:
        return detections

    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: List[Detection] = []
    for det in ordered:
        if all(_box_iou_px(det.box_px, k.box_px) < iou_threshold for k in kept):
            kept.append(det)
    return kept
