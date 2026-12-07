"""
emergency_classifier.py
───────────────────────
Multi-feature emergency vehicle classifier.

Because standard COCO models label ambulances as "car" or "truck", pure
class-based detection is insufficient.  This classifier analyses NINE
independent visual features extracted from the bounding-box ROI and
combines them into a weighted score.

AMBULANCE features  (9 features, weights sum to 1.0)
─────────────────────────────────────────────────────
  1. white_ratio      – dominant white body panels
  2. near_white_ratio – light grey / off-white panels
  3. red_ratio        – red markings, cross symbol, warning lights
  4. blue_ratio       – blue emergency lights (India / Europe)
  5. orange_ratio     – hi-vis orange stripes
  6. edge_density     – reflective stripes → high Canny edge density
  7. brightness_var   – high V-channel variance (light vs dark zones)
  8. aspect_score     – boxy van shape (width/height ∈ [1.0, 3.0])
  9. dual_zone_score  – upper/lower half have different dominant hues

FIRE TRUCK features  (6 features, weights sum to 1.0)
──────────────────────────────────────────────────────
  1. red_ratio        – dominant red/orange body
  2. yellow_ratio     – yellow safety stripes
  3. edge_density     – high edge density
  4. brightness_var   – high-contrast markings
  5. aspect_score     – long truck shape (width/height ∈ [1.5, 5.0])
  6. dual_zone_score  – red body + yellow stripe zones
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from detector import Detection, _box_iou_px

try:
    import pytesseract
    _OCR_AVAILABLE = True
except ImportError:
    pytesseract = None
    _OCR_AVAILABLE = False


def _resolve_tesseract_cmd() -> str:
    """Resolve the Tesseract binary from config.TESSERACT_CMD with PATH fallback."""
    configured = getattr(config, "TESSERACT_CMD", "")
    if configured and os.path.exists(configured):
        return configured
    return shutil.which("tesseract") or configured


# ─────────────────────────────────────────────────────────────────────
@dataclass
class EmergencyResult:
    is_emergency : bool
    vehicle_type : str                        # "ambulance" | "fire_truck" | "normal"
    score        : float                      # 0.0 – 1.0
    features     : Dict[str, float] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────
class EmergencyClassifier:
    """
    Multi-feature emergency vehicle classifier.
    Call .begin_frame() once per frame (optional), then .classify(frame_bgr, detection) → EmergencyResult
    """

    def __init__(self) -> None:
        self._frame_idx: int = 0
        self._ocr_calls_this_frame: int = 0
        # List of (box_px, frame_idx, cached_EmergencyResult_or_None)
        self._ocr_cache: List[Tuple[Tuple[int, int, int, int], int, Optional[EmergencyResult]]] = []
        # List of (box_px, last_emergency_frame_idx, EmergencyResult) for label hysteresis
        self._hysteresis_cache: List[Tuple[Tuple[int, int, int, int], int, EmergencyResult]] = []
        if _OCR_AVAILABLE and pytesseract is not None:
            pytesseract.pytesseract.tesseract_cmd = _resolve_tesseract_cmd()

    def begin_frame(self) -> None:
        """Advance frame counter, reset per-frame OCR budget, and expire stale cache entries."""
        self._frame_idx += 1
        self._ocr_calls_this_frame = 0
        hit_ttl  = max(1, getattr(config, "OCR_HIT_TTL_FRAMES", 10))
        miss_ttl = max(1, getattr(config, "OCR_MISS_TTL_FRAMES", 2))
        self._ocr_cache = [
            entry for entry in self._ocr_cache
            if (self._frame_idx - entry[1]) < (hit_ttl if entry[2] is not None else miss_ttl)
        ]
        hold_frames = max(0, getattr(config, "EMERGENCY_HOLD_FRAMES", 4))
        self._hysteresis_cache = [
            entry for entry in self._hysteresis_cache
            if (self._frame_idx - entry[1]) <= hold_frames
        ]

    def _lookup_ocr_cache(
        self, box_px: Tuple[int, int, int, int]
    ) -> Tuple[bool, Optional[EmergencyResult]]:
        """Return (cache_hit, cached_result) for a box matching a recent OCR check."""
        hit_ttl    = max(1, getattr(config, "OCR_HIT_TTL_FRAMES", 10))
        miss_ttl   = max(1, getattr(config, "OCR_MISS_TTL_FRAMES", 2))
        iou_thresh = getattr(config, "OCR_CACHE_IOU_THRESHOLD", 0.50)
        best_iou = 0.0
        best_entry = None
        for cached_box, frame_idx, cached_res in self._ocr_cache:
            ttl = hit_ttl if cached_res is not None else miss_ttl
            if (self._frame_idx - frame_idx) >= ttl:
                continue
            iou = _box_iou_px(box_px, cached_box)
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_entry = cached_res
        if best_iou > 0.0:
            return True, best_entry
        return False, None

    def _record_emergency_hold(
        self, box_px: Tuple[int, int, int, int], result: EmergencyResult
    ) -> None:
        """Record an active emergency detection for temporal label hysteresis."""
        iou_thresh = getattr(config, "OCR_CACHE_IOU_THRESHOLD", 0.50)
        updated: List[Tuple[Tuple[int, int, int, int], int, EmergencyResult]] = []
        replaced = False
        for cached_box, f_idx, cached_res in self._hysteresis_cache:
            if not replaced and _box_iou_px(box_px, cached_box) >= iou_thresh:
                updated.append((box_px, self._frame_idx, result))
                replaced = True
            else:
                updated.append((cached_box, f_idx, cached_res))
        if not replaced:
            updated.append((box_px, self._frame_idx, result))
        self._hysteresis_cache = updated

    def _lookup_emergency_hold(
        self, box_px: Tuple[int, int, int, int]
    ) -> Optional[EmergencyResult]:
        """Return a recent emergency result if the box matches within EMERGENCY_HOLD_FRAMES."""
        hold_frames = max(0, getattr(config, "EMERGENCY_HOLD_FRAMES", 4))
        if hold_frames == 0:
            return None
        iou_thresh = getattr(config, "OCR_CACHE_IOU_THRESHOLD", 0.50)
        best_iou = 0.0
        best_res = None
        for cached_box, frame_idx, cached_res in self._hysteresis_cache:
            if (self._frame_idx - frame_idx) > hold_frames:
                continue
            iou = _box_iou_px(box_px, cached_box)
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_res = cached_res
        return best_res

    # ── public API ────────────────────────────────────────────────────
    def classify(
        self,
        frame_bgr: np.ndarray,
        det: Detection,
    ) -> EmergencyResult:

        # ── PRIORITY 0: direct custom-model prediction (when standalone YOLO is trusted) ──
        emergency_hint = getattr(det, "emergency_hint", None)
        if not getattr(config, "YOLO_VERIFY_WITH_CLASSIFIER", True):
            if emergency_hint:
                res = EmergencyResult(
                    is_emergency=True,
                    vehicle_type=emergency_hint,
                    score=det.score,
                    features={"ocr": "model_direct"},
                )
                self._record_emergency_hold(det.box_px, res)
                return res
            if getattr(det, "from_multiclass_detector", False):
                return EmergencyResult(
                    is_emergency=False,
                    vehicle_type="normal",
                    score=det.score,
                    features={"ocr": "model_direct"},
                )

        x1, y1, x2, y2 = det.box_px
        w_box = x2 - x1
        h_box = y2 - y1

        if w_box < 10 or h_box < 10:
            return EmergencyResult(False, "normal", 0.0)

        total = w_box * h_box
        if total < config.MIN_BOX_AREA_PX:
            return EmergencyResult(False, "normal", 0.0)

        roi = frame_bgr[y1:y2, x1:x2].copy()

        # ── PRIORITY 1: OCR text check (cached + throttled) ───────────
        # If the word "AMBULANCE", "FIRE" etc. is visible on the vehicle,
        # override everything and immediately declare emergency.
        cache_hit, cached_ocr = self._lookup_ocr_cache(det.box_px)
        if cache_hit:
            if cached_ocr is not None:
                self._record_emergency_hold(det.box_px, cached_ocr)
                return cached_ocr
        elif (
            _OCR_AVAILABLE
            and total >= config.OCR_MIN_PIXELS
            and self._ocr_calls_this_frame < getattr(config, "OCR_MAX_PER_FRAME", 2)
        ):
            self._ocr_calls_this_frame += 1
            ocr_result = self._ocr_check(roi, total)
            self._ocr_cache.append((det.box_px, self._frame_idx, ocr_result))
            if ocr_result is not None:
                self._record_emergency_hold(det.box_px, ocr_result)
                return ocr_result

        # ── PRIORITY 2: colour + structural scoring ───────────────────
        hsv   = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # ── Feature 1–6: colour ratios ────────────────────────────────
        red_r         = self._colour_ratio(hsv, config.RED_LOWER1,        config.RED_UPPER1,        total,
                                           config.RED_LOWER2, config.RED_UPPER2)
        white_r       = self._colour_ratio(hsv, config.WHITE_LOWER,       config.WHITE_UPPER,       total)
        near_white_r  = self._colour_ratio(hsv, config.NEAR_WHITE_LOWER,  config.NEAR_WHITE_UPPER,  total)
        yellow_r      = self._colour_ratio(hsv, config.YELLOW_LOWER,      config.YELLOW_UPPER,      total)
        blue_r        = self._colour_ratio(hsv, config.BLUE_LOWER,        config.BLUE_UPPER,        total)
        # Orange: dual-range to cover deep orange-red through bright orange
        orange_r      = self._colour_ratio(hsv, config.ORANGE_LOWER,      config.ORANGE_UPPER,      total,
                                           config.ORANGE_LOWER2, config.ORANGE_UPPER2)
        # Green medical cross (bounded ratio avoids solid-green normal cars)
        green_cross_r = self._colour_ratio(hsv, config.GREEN_CROSS_LOWER, config.GREEN_CROSS_UPPER, total)

        # Normalise each colour feature to [0, 1] with realistic vehicle-box ceilings
        white_feat      = _norm(white_r,      config.WHITE_PIXEL_RATIO,  hi=0.50)
        near_white_feat = _norm(near_white_r, config.NEAR_WHITE_RATIO,   hi=0.60)
        red_feat        = _norm(red_r,        config.RED_PIXEL_RATIO,    hi=0.18)
        yellow_feat     = _norm(yellow_r,     config.YELLOW_PIXEL_RATIO, hi=0.22)
        blue_feat       = _norm(blue_r,       config.BLUE_PIXEL_RATIO,   hi=0.10)
        orange_feat     = _norm(orange_r,     config.ORANGE_PIXEL_RATIO, hi=0.18)
        if config.GREEN_CROSS_MIN_RATIO <= green_cross_r <= config.GREEN_CROSS_MAX_RATIO:
            green_cross_feat = _norm(
                green_cross_r,
                config.GREEN_CROSS_MIN_RATIO,
                hi=config.GREEN_CROSS_MAX_RATIO,
            )
        else:
            green_cross_feat = 0.0

        # Gate yellow credit on white body presence so solid yellow buses/taxis don't trigger ambulance
        white_presence   = max(white_feat, near_white_feat)
        yellow_amb_feat  = yellow_feat * white_presence
        amb_stripe_feat  = min(1.0, orange_feat + 0.75 * yellow_amb_feat)
        amb_marking_feat = max(red_feat, green_cross_feat)
        has_amb_marking  = (
            amb_marking_feat > 0.0
            or amb_stripe_feat > 0.0
            or blue_feat > 0.0
        )

        # ── Feature 7: edge density (reflective stripes) ──────────────
        edges     = cv2.Canny(gray, config.EDGE_CANNY_LOW, config.EDGE_CANNY_HIGH)
        edge_r    = float(np.count_nonzero(edges)) / total
        edge_feat = _norm(edge_r, config.EDGE_DENSITY_AMBULANCE, hi=0.22)

        # ── Feature 8: brightness (V-channel) variance ────────────────
        bright_var      = float(np.var(hsv[:, :, 2].astype(np.float32)))
        bright_feat_amb = _norm(bright_var, config.BRIGHTNESS_VAR_AMBULANCE, hi=8000.0)
        bright_feat_ft  = _norm(bright_var, config.BRIGHTNESS_VAR_FIRETRUCK, hi=8000.0)

        # ── Feature 9a: aspect ratio ──────────────────────────────────
        aspect       = w_box / max(h_box, 1)
        asp_feat_amb = _aspect_score(aspect, config.AMBULANCE_ASPECT_MIN, config.AMBULANCE_ASPECT_MAX)
        asp_feat_ft  = _aspect_score(aspect, config.FIRETRUCK_ASPECT_MIN, config.FIRETRUCK_ASPECT_MAX)

        # ── Feature 9b: dual-colour zone ──────────────────────────────
        dual_feat = self._dual_zone_score(hsv)

        # ── Weighted ambulance score ──────────────────────────────────
        amb_score = (
            config.AMB_W_WHITE      * white_feat       +
            config.AMB_W_NEAR_WHITE * near_white_feat  +
            config.AMB_W_RED        * amb_marking_feat +
            config.AMB_W_BLUE       * blue_feat        +
            config.AMB_W_ORANGE     * amb_stripe_feat  +
            config.AMB_W_EDGE       * edge_feat        +
            config.AMB_W_BRIGHTNESS * bright_feat_amb  +
            config.AMB_W_ASPECT     * asp_feat_amb     +
            config.AMB_W_DUAL_ZONE  * dual_feat
        )

        # ── Weighted fire-truck score ─────────────────────────────────
        ft_score = (
            config.FT_W_RED        * red_feat        +
            config.FT_W_YELLOW     * yellow_feat     +
            config.FT_W_EDGE       * edge_feat       +
            config.FT_W_BRIGHTNESS * bright_feat_ft  +
            config.FT_W_ASPECT     * asp_feat_ft     +
            config.FT_W_DUAL_ZONE  * dual_feat
        )

        # ── Hybrid YOLO hint boost & physical verification ────────────
        yolo_boost = getattr(config, "YOLO_HINT_SCORE_BOOST", 0.20)
        amb_yolo_ok = True
        ft_yolo_ok  = True
        if emergency_hint == "ambulance":
            amb_score = min(1.0, amb_score + yolo_boost)
            amb_yolo_ok = (
                (white_r >= config.WHITE_PIXEL_RATIO or near_white_r >= config.NEAR_WHITE_RATIO)
                and has_amb_marking
            )
        elif emergency_hint == "fire_truck":
            ft_score = min(1.0, ft_score + yolo_boost)
            ft_yolo_ok = red_r >= getattr(config, "FIRETRUCK_MIN_RED_RATIO", 0.05)

        features = {
            "white":       round(white_r,       3),
            "near_white":  round(near_white_r,  3),
            "red":         round(red_r,         3),
            "blue":        round(blue_r,        3),
            "yellow":      round(yellow_r,      3),
            "orange":      round(orange_r,      3),   # shown in debug
            "green_cross": round(green_cross_r, 3),
            "edge":        round(edge_r,        3),
            "bright_var":  round(bright_var,    1),
            "aspect":      round(aspect,        2),
            "dual_zone":   round(dual_feat,     3),
            "amb_score":   round(amb_score,     3),
            "ft_score":    round(ft_score,      3),
            "ocr":         "none",
        }

        # ── Decision ──────────────────────────────────────────────────
        amb_threshold = max(config.EMERGENCY_SCORE_THRESHOLD, config.AMBULANCE_SCORE_THRESHOLD)
        ft_threshold  = max(config.EMERGENCY_SCORE_THRESHOLD, config.FIRETRUCK_SCORE_THRESHOLD)

        if has_amb_marking and amb_yolo_ok and amb_score >= amb_threshold and amb_score >= ft_score:
            res = EmergencyResult(True, "ambulance", amb_score, features)
            self._record_emergency_hold(det.box_px, res)
            return res
        if ft_yolo_ok and ft_score >= ft_threshold and ft_score > amb_score:
            res = EmergencyResult(True, "fire_truck", ft_score, features)
            self._record_emergency_hold(det.box_px, res)
            return res

        # ── PRIORITY 3: temporal hysteresis (prevent frame-to-frame flicker) ──
        held = self._lookup_emergency_hold(det.box_px)
        if held is not None:
            return EmergencyResult(True, held.vehicle_type, max(held.score * 0.9, amb_score, ft_score), features)

        return EmergencyResult(False, "normal", max(amb_score, ft_score), features)

    # ── OCR text check ────────────────────────────────────────────────
    @staticmethod
    def _ocr_check(roi: np.ndarray, area: int) -> "EmergencyResult | None":
        """
        Run Tesseract on a CLAHE-enhanced ROI crop.
        Returns EmergencyResult immediately if a keyword is found,
        or None to fall through to colour scoring.
        """
        if not _OCR_AVAILABLE or pytesseract is None or area < config.OCR_MIN_PIXELS:
            return None

        pytesseract.pytesseract.tesseract_cmd = _resolve_tesseract_cmd()

        # ── pre-process for better OCR accuracy ──
        # 1. Upscale small crops while capping maximum dimension to avoid slow OCR
        h, w = roi.shape[:2]
        max_dim = getattr(config, "OCR_MAX_DIM", 640)
        scale = max(1.0, 200.0 / max(min(h, w), 1))
        if max(h, w) * scale > max_dim:
            scale = max(1.0, max_dim / max(h, w))
        if scale > 1.0:
            enlarged = cv2.resize(
                roi,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            enlarged = roi

        # 2. CLAHE local contrast enhancement preserves coloured lettering (e.g. red on white)
        gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
        if hasattr(cv2, "createCLAHE"):
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
        else:
            enhanced = gray

        # 3. Run tesseract (PSM 11 = sparse text across vehicle body)
        try:
            raw_text = pytesseract.image_to_string(
                enhanced,
                config="--psm 11 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 "
            )
        except Exception:
            return None

        text_lower = raw_text.lower().strip()
        if not text_lower:
            return None

        # ── keyword matching ──
        for kw in config.AMBULANCE_TEXT_KEYWORDS:
            if kw in text_lower:
                return EmergencyResult(
                    is_emergency=True,
                    vehicle_type="ambulance",
                    score=config.OCR_MATCH_SCORE,
                    features={"ocr": f"matched:'{kw}'", "raw": text_lower[:40]},
                )

        for kw in config.FIRETRUCK_TEXT_KEYWORDS:
            if kw in text_lower:
                return EmergencyResult(
                    is_emergency=True,
                    vehicle_type="fire_truck",
                    score=config.OCR_MATCH_SCORE,
                    features={"ocr": f"matched:'{kw}'", "raw": text_lower[:40]},
                )

        return None

    # ── private helpers ───────────────────────────────────────────────
    @staticmethod
    def _colour_ratio(
        hsv: np.ndarray,
        lower1: tuple, upper1: tuple,
        total: int,
        lower2: tuple = None, upper2: tuple = None,
    ) -> float:
        mask = cv2.inRange(hsv, np.array(lower1), np.array(upper1))
        if lower2 is not None:
            mask = cv2.bitwise_or(mask,
                                  cv2.inRange(hsv, np.array(lower2), np.array(upper2)))
        return float(cv2.countNonZero(mask)) / max(total, 1)

    @staticmethod
    def _dual_zone_score(hsv: np.ndarray) -> float:
        """
        Splits ROI top/bottom AND left/right, compares mean hue.
        A large hue gap = two distinct colour zones (ambulance body vs stripe).
        """
        h, w = hsv.shape[:2]
        if h < 6 or w < 6:
            return 0.0

        top_hue = float(np.mean(hsv[:h // 2, :, 0]))
        bot_hue = float(np.mean(hsv[h // 2:, :, 0]))
        lft_hue = float(np.mean(hsv[:, :w // 2, 0]))
        rgt_hue = float(np.mean(hsv[:, w // 2:, 0]))
        hue_diff = max(abs(top_hue - bot_hue), abs(lft_hue - rgt_hue))

        return _norm(hue_diff, config.DUAL_ZONE_HUE_DIFF, hi=90.0)


# ─────────────────────────────────────────────────────────────────────
# Normalisation helpers
# ─────────────────────────────────────────────────────────────────────

def _norm(value: float, lo: float, hi: float) -> float:
    """Linear normalise: 0 when value≤lo, 1 when value≥hi."""
    if value <= lo:
        return 0.0
    if value >= hi:
        return 1.0
    return (value - lo) / (hi - lo)


def _aspect_score(aspect: float, lo: float, hi: float) -> float:
    """
    Returns ~1.0 when aspect ratio is inside [lo, hi], falling off outside.
    """
    if lo <= aspect <= hi:
        centre = (lo + hi) / 2.0
        half   = (hi - lo) / 2.0
        return 1.0 - abs(aspect - centre) / half * 0.3
    if aspect < lo:
        return max(0.0, 1.0 - (lo - aspect) / max(lo, 1))
    return max(0.0, 1.0 - (aspect - hi) / max(hi, 1))
