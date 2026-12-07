"""
Configuration file for Emergency Vehicle Detection System – MVP
"""

import os

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# TensorFlow Hub SSD MobileNetV2 (COCO 2017)
TF_HUB_MODEL_URL = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
SAVED_MODEL_PATH = os.path.join(MODELS_DIR, "ssd_mobilenet_v2")

# ─────────────────────────────────────────────
# OCR  (Tesseract)
# ─────────────────────────────────────────────
TESSERACT_CMD = "/opt/homebrew/bin/tesseract"   # macOS Homebrew path

# Keywords that instantly confirm an emergency vehicle (case-insensitive)
# Partial match is used – e.g. "AMBUL" catches misspelled/partial reads
# Includes mirrored hood lettering ("ECNALUBMA") common on ambulances
AMBULANCE_TEXT_KEYWORDS = [
    "ambulance", "ambul", "ecnalubma", "ecna", "lubma",
    "108", "102",                       # India national emergency / ambulance
    "ems", "emergency", "rescue",
    "govt ambulance", "govt. ambulance",
]
FIRETRUCK_TEXT_KEYWORDS = [
    "fire", "firetruck", "fire truck",
    "fire brigade", "fire dept",
    "101",                              # India fire emergency
]

# OCR confidence: score returned when text keyword is matched
OCR_MATCH_SCORE = 0.98

# Minimum ROI size for OCR to run (avoid blurry tiny crops)
OCR_MIN_PIXELS = 4000   # width * height

# OCR performance throttling & caching
OCR_MAX_DIM             = 640   # cap upscaled ROI longest edge (px)
OCR_HIT_TTL_FRAMES      = 10    # reuse positive OCR matches for N frames
OCR_MISS_TTL_FRAMES     = 2     # retry OCR misses quickly after N frames
OCR_CACHE_IOU_THRESHOLD = 0.50  # minimum IoU to match a previous frame's OCR cache
OCR_MAX_PER_FRAME       = 2     # max fresh Tesseract calls per frame

# Temporal smoothing (label hysteresis)
EMERGENCY_HOLD_FRAMES   = 4     # hold emergency label across brief score dips

# ─────────────────────────────────────────────
# Detection
# ─────────────────────────────────────────────
DETECTOR_BACKEND     = "ssd"       # "ssd" (TF Hub COCO) | "yolo" (custom Ultralytics model)
YOLO_MODEL_PATH      = os.path.join(MODELS_DIR, "emergency_yolo.pt")
YOLO_EMERGENCY_CLASSES = {
    "ambulance": "ambulance",
    "ambulance_on": "ambulance",
    "ambulance_off": "ambulance",
    "fire_truck": "fire_truck",
    "firetruck": "fire_truck",
    "firetruck_on": "fire_truck",
    "firetruck_off": "fire_truck",
    "fire truck": "fire_truck",
}
# When True, YOLO emergency predictions are verified by OCR / colour cues
# (set False when using a multi-class YOLO model trained with normal cars/trucks).
YOLO_VERIFY_WITH_CLASSIFIER = False
YOLO_HINT_SCORE_BOOST        = 0.20
FIRETRUCK_MIN_RED_RATIO      = 0.05   # require >=5% red pixels (or OCR) to confirm YOLO fire_truck
CONFIDENCE_THRESHOLD = 0.45   # minimum score to show a detection
NMS_IOU_THRESHOLD    = 0.45   # IOU threshold for Non-Max Suppression
INPUT_SIZE           = (320, 320)  # model input resolution

# ─────────────────────────────────────────────
# COCO class IDs relevant to vehicles
#   COCO indices start at 1
#   1=person, 2=bicycle, 3=car, 4=motorcycle,
#   6=bus, 8=truck, 9=boat, ...
# ─────────────────────────────────────────────
# Include car(3) because SSD-COCO frequently labels ambulances as 'car'
VEHICLE_CLASS_IDS = {2, 3, 4, 6, 8}       # bicycle, car, motorcycle, bus, truck

COCO_LABELS = {
    1:  "person",
    2:  "bicycle",
    3:  "car",
    4:  "motorcycle",
    5:  "airplane",
    6:  "bus",
    7:  "train",
    8:  "truck",
    9:  "boat",
    10: "traffic light",
    13: "stop sign",
    17: "cat",
    18: "dog",
    # … extend as needed
}

# ─────────────────────────────────────────────
# Emergency Vehicle Classifier
# ─────────────────────────────────────────────

# ══════════════════════════════════════════════════════
# COLOUR THRESHOLDS  (HSV)
# ══════════════════════════════════════════════════════

# ── Red / orange (warning lights, fire-truck body, ambulance cross) ──
RED_LOWER1 = (0,   100, 70)
RED_UPPER1 = (12,  255, 255)
RED_LOWER2 = (158, 100, 70)
RED_UPPER2 = (180, 255, 255)

# ── Bright white (ambulance body, panels) ──
# Two tiers: strict-white and near-white (light grey panels)
WHITE_LOWER        = (0,   0,   210)
WHITE_UPPER        = (180, 35,  255)
NEAR_WHITE_LOWER   = (0,   0,   180)
NEAR_WHITE_UPPER   = (180, 60,  255)

# ── Yellow / lime-yellow (fire-truck stripes, hi-vis) ──
YELLOW_LOWER = (18, 100, 100)
YELLOW_UPPER = (38, 255, 255)

# ── Blue (ambulance emergency lights / Star of Life) ──
BLUE_LOWER = (95,  80,  50)
BLUE_UPPER = (130, 255, 255)

# ── Orange (Indian ambulance stripes – wider range to catch TATA/Maruti) ──
# Covers deep orange-red → bright orange → orange-yellow
ORANGE_LOWER  = (4,   70,  80)    # wider: catches dull/shadowed orange
ORANGE_UPPER  = (25, 255, 255)
ORANGE_LOWER2 = (0,   70, 120)    # catches very red-orange (hue wraps near 0)
ORANGE_UPPER2 = (5,  220, 255)

# ── Green (medical cross background sometimes green) ──
GREEN_CROSS_LOWER = (55, 80, 80)
GREEN_CROSS_UPPER = (90, 255, 255)

# ── Pixel ratio thresholds for green cross ──
GREEN_CROSS_MIN_RATIO = 0.01   # ≥ 1 % green (medical cross emblem)
GREEN_CROSS_MAX_RATIO = 0.25   # ≤ 25 % green (ignore solid green vehicles)

# ══════════════════════════════════════════════════════
# PIXEL RATIO THRESHOLDS  (fraction of bounding-box area)
# ══════════════════════════════════════════════════════
RED_PIXEL_RATIO       = 0.02   # ≥ 2 % red (catches Battenburg checkers / cross / roof)
WHITE_PIXEL_RATIO     = 0.12   # ≥12 % strict-white  (lowered – screen/photo shows less pure white)
NEAR_WHITE_RATIO      = 0.20   # ≥20 % near-white
YELLOW_PIXEL_RATIO    = 0.06   # ≥ 6 % yellow (fire stripes & ambulance yellow hood/checkers)
BLUE_PIXEL_RATIO      = 0.008  # ≥ 0.8 % blue (Star of Life / lightbar)
ORANGE_PIXEL_RATIO    = 0.03   # ≥ 3 % orange  (lowered – Indian ambulances)

# ══════════════════════════════════════════════════════
# SHAPE / STRUCTURAL PARAMETERS
# ══════════════════════════════════════════════════════

# Bounding-box aspect ratio (width / height)
# Ambulances are boxy vans:  1.1 – 2.8
# Fire trucks (ladder):      1.8 – 4.0
AMBULANCE_ASPECT_MIN  = 1.0
AMBULANCE_ASPECT_MAX  = 3.0
FIRETRUCK_ASPECT_MIN  = 1.5
FIRETRUCK_ASPECT_MAX  = 5.0

# Minimum bounding-box area (px²) — ignore tiny blobs
MIN_BOX_AREA_PX = 2500   # ~ 50×50 pixels

# ── Edge density (Canny) ──
# Ambulances have reflective stripes → lots of edges
# Value = edge_pixels / total_pixels
EDGE_DENSITY_AMBULANCE  = 0.06   # ≥ 6 % edge pixels
EDGE_CANNY_LOW          = 50
EDGE_CANNY_HIGH         = 150

# ── Brightness variance ──
# Reflective markings create high contrast even on a white body
BRIGHTNESS_VAR_AMBULANCE  = 800    # variance of V-channel ≥ 800
BRIGHTNESS_VAR_FIRETRUCK  = 600

# ── Dual-colour zone check ──
# Ambulances almost always have TWO visually distinct colour zones
# (e.g., white body + coloured stripe).  We measure this by splitting
# the ROI top/bottom and comparing mean hue distance.
DUAL_ZONE_HUE_DIFF   = 25    # top-half vs bottom-half mean hue diff ≥ 25

# ══════════════════════════════════════════════════════
# SCORING WEIGHTS  (must sum to 1.0 per vehicle type)
# ══════════════════════════════════════════════════════

# Ambulance feature weights  (Indian ambulances → orange is dominant cue)
AMB_W_WHITE       = 0.18   # white body
AMB_W_NEAR_WHITE  = 0.15   # near-white / light grey panels
AMB_W_RED         = 0.10   # red markings / cross / lights
AMB_W_BLUE        = 0.07   # blue emergency lights
AMB_W_ORANGE      = 0.22   # ← boosted: Indian ambulance orange stripes
AMB_W_EDGE        = 0.10   # reflective stripe edge density
AMB_W_BRIGHTNESS  = 0.07   # brightness variance
AMB_W_ASPECT      = 0.06   # boxy aspect ratio
AMB_W_DUAL_ZONE   = 0.05   # dual colour zone
# Total = 1.00

# Fire truck feature weights
FT_W_RED          = 0.35
FT_W_YELLOW       = 0.25
FT_W_EDGE         = 0.15
FT_W_BRIGHTNESS   = 0.10
FT_W_ASPECT       = 0.10
FT_W_DUAL_ZONE    = 0.05
# Total = 1.00

# ── Decision threshold ──
EMERGENCY_SCORE_THRESHOLD  = 0.30   # global minimum emergency score floor
AMBULANCE_SCORE_THRESHOLD  = 0.30   # OCR bypass sets score=0.98 so this only matters for colour-only path
FIRETRUCK_SCORE_THRESHOLD  = 0.35

# ─────────────────────────────────────────────
# Traffic Signal Simulation
# ─────────────────────────────────────────────
GREEN_DURATION_SECONDS = 5           # seconds signal stays GREEN after detection
SIGNAL_CIRCLE_RADIUS   = 30          # px radius of signal indicator circle
SIGNAL_POSITION        = "top-right" # "top-right" | "top-left" | "bottom-right" | "bottom-left"

# ─────────────────────────────────────────────
# Display / UI
# ─────────────────────────────────────────────
WINDOW_TITLE   = "Emergency Vehicle Detection System – MVP"
FONT_SCALE     = 0.55
FONT_THICKNESS = 1

# Colours (BGR)
COLOR_NORMAL_BOX    = (0, 255, 0)      # green  – normal vehicle
COLOR_EMERGENCY_BOX = (0, 0, 255)      # red    – emergency vehicle
COLOR_TEXT          = (255, 255, 255)  # white
COLOR_ALERT_BG      = (0, 0, 200)      # dark-red alert banner
COLOR_GREEN_SIGNAL  = (0, 220, 0)
COLOR_RED_SIGNAL    = (0, 0, 220)
COLOR_OVERLAY_BG    = (30, 30, 30)     # HUD background

# Alert banner
ALERT_TEXT       = "EMERGENCY VEHICLE DETECTED!"
ALERT_FONT_SCALE = 0.85
ALERT_THICKNESS  = 2

# Frames-per-second target for display throttle
TARGET_FPS = 30
