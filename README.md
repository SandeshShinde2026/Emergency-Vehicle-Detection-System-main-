# 🚨 Emergency Vehicle Detection System

> Real-time deep learning system that detects emergency vehicles (ambulances, fire trucks) from a webcam or video file, triggers traffic signal simulation, and displays live alerts.

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20+-orange.svg)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-green.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

1. [Overview](#-overview)
2. [Features](#-features)
3. [Requirements](#-requirements)
4. [Installation](#-installation)
5. [Usage](#-usage)
6. [How It Works](#-how-it-works)
7. [Configuration](#-configuration)
8. [Troubleshooting](#-troubleshooting)
9. [Technical Stack](#-technical-stack)
10. [Future Roadmap](#-future-roadmap)
11. [References](#-references)

---

## 🎯 Overview

This project implements an intelligent traffic management system that automatically detects emergency vehicles and simulates traffic signal control to prioritize their passage. The system uses computer vision and deep learning to identify ambulances and fire trucks in real-time video streams.

### Key Capabilities
- **Real-time vehicle detection** using SSD MobileNetV2
- **Two-layer emergency classification**: OCR text detection + 9-feature visual analysis
- **Traffic signal simulation** with automatic priority switching
- **Live video annotation** with bounding boxes, confidence scores, and debug info
- **Flexible input sources**: webcam or video files

---

## ✨ Features

- 🎥 **Multi-source support**: Webcam, video files, or different camera indices
- 🔍 **Dual-layer detection**: OCR for text recognition ("AMBULANCE", "FIRE") + color/structure analysis
- 🚦 **Smart signal control**: Automatic RED → GREEN switching with countdown timer
- 📊 **Real-time HUD**: FPS, inference time, vehicle count, feature scores
- 💾 **Video export**: Save annotated output for analysis
- ⚙️ **Fully configurable**: All thresholds and parameters in `config.py`
- 🖥️ **Headless mode**: Run without GUI for server deployments

---

## 📦 Requirements

| Requirement | Version | Notes |
|---|---|---|
| **macOS** | Monterey 12+ | Apple Silicon or Intel |
| **Python** | 3.12.x | ⚠️ TensorFlow does not support Python 3.13+ |
| **Tesseract OCR** | 5.x | Installed via Homebrew |
| **Disk Space** | ~500 MB | For model + packages |
| **RAM** | 8 GB | 4 GB minimum |

---

## 🚀 Installation

### Step 1: Install Python 3.12

TensorFlow requires Python **3.12 or lower**. macOS ships with Python 3.13+ which is incompatible.

```bash
# Install Homebrew (if not already installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Python 3.12
brew install python@3.12

# Verify installation
/opt/homebrew/bin/python3.12 --version
```

### Step 2: Install Tesseract OCR

Tesseract reads emergency vehicle text ("AMBULANCE", "FIRE BRIGADE") for instant detection.

```bash
brew install tesseract

# Verify installation
tesseract --version
```

> **Note for Intel Mac users**: Tesseract may be at `/usr/local/bin/tesseract`. Update `TESSERACT_CMD` in `config.py` if needed.

### Step 3: Clone and Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/emergency-vehicle-detection.git
cd emergency-vehicle-detection

# Create virtual environment with Python 3.12
/opt/homebrew/bin/python3.12 -m venv .venv

# Activate virtual environment
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows
```

### Step 4: Install Python Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt

# Fix setuptools compatibility (if needed)
pip install "setuptools<72"
```

**Why `setuptools<72`?** TensorFlow Hub requires `pkg_resources`, which was removed in setuptools 72+.

### Step 5: Download Detection Model

Download the SSD MobileNetV2 model (~30 MB) and cache it locally:

```bash
python download_model.py
```

Expected output:
```
[download_model] Downloading SSD MobileNetV2 from TF Hub …
[download_model] Saving to models/ssd_mobilenet_v2 …
[download_model] Done! Model size: 28.4 MB
```

This only needs to be run **once**. The model is reused for all future runs.

---

## 🎮 Usage

### Basic Usage

```bash
# Run with default webcam
python main.py

# Use a video file
python main.py --source traffic_video.mp4

# Use external webcam (index 1)
python main.py --source 1
```

### Advanced Options

```bash
# Save annotated output video
python main.py --source input.mp4 --output result.avi

# Run in headless mode (no GUI window)
python main.py --source input.mp4 --output result.avi --no-display

# Override detection confidence threshold
python main.py --confidence 0.50
```

### CLI Arguments

| Flag | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index (int) or path to video file (str) |
| `--output` | None | Save annotated video to this path (e.g., `output.avi`) |
| `--no-display` | False | Disable GUI window (headless mode) |
| `--confidence` | `0.45` | Minimum detection confidence (0.0–1.0) |
| `--backend` | `ssd` | Detector backend: `ssd` (TF Hub) or `yolo` (custom Ultralytics model) |
| `--model` | None | Custom SavedModel dir (`ssd`) or `.pt` weights path (`yolo`) |

### Custom Fine-Tuned YOLO Model (Optional Accuracy Upgrade)

For production traffic or varied lighting, you can fine-tune a dedicated YOLO model that detects `ambulance` and `fire_truck` directly without relying on color heuristics:

```bash
pip install ultralytics
cp dataset.yaml.example dataset.yaml   # point to your YOLO-format dataset
python train_yolo.py --data dataset.yaml --epochs 50 --device mps
python main.py --backend yolo --model models/emergency_yolo.pt
```

**Controls:**
- Press **Q** or **ESC** to quit
- Press **Space** to pause/resume

---

## 🎨 On-Screen Display

```
┌─────────────────────────────────────────────────┐  ┌──────────┐
│ FPS: 22.4                                        │  │    🔴    │
│ Inference: 41.2 ms                               │  │   RED    │
│ Vehicles: 2                                      │  │   (8s)   │
│                                                  │  └──────────┘
│   ┌──────────────────────┐                       │
│   │ Ambulance [70%]      │  ← RED BOX            │
│   │ W:0.42 O:0.21 R:0.05 │  ← Color features     │
│   │ amb:0.44  ft:0.11    │  ← Classifier scores  │
│   │ OCR: 'ambulance'     │  ← Text match         │
│   └──────────────────────┘                       │
│                                                  │
│ ════════ EMERGENCY VEHICLE DETECTED! ════════    │
└─────────────────────────────────────────────────┘
```

### Display Elements

| Element | Description |
|---|---|
| **Green box** | Normal vehicle detected |
| **Red box** | Emergency vehicle detected |
| **Label** | Vehicle class + MobileNet confidence % |
| `W / O / R / E` | White / Orange / Red / Edge-density ratios (debug) |
| `amb / ft` | Ambulance / Fire-truck classifier scores |
| `OCR: matched` | Text detection result (cyan text) |
| **Signal indicator** | 🔴 RED / 🟢 GREEN with countdown timer |
| **Alert banner** | Bottom banner when emergency detected |

---

## 🧠 How It Works

### System Architecture

```
┌─────────────────┐
│  Video Input    │  (Webcam / File)
└────────┬────────┘
         │
         ▼
┌─────────────────────────┐
│  SSD MobileNetV2        │  TensorFlow Hub (COCO-trained)
│  Object Detection       │  Detects: bicycle, car, motorcycle, bus, truck
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│ Emergency Classifier    │  Two-layer approach:
│ ┌─────────────────────┐ │  1. OCR text detection
│ │ Layer 1: OCR        │ │  2. 9-feature visual analysis
│ │ Layer 2: Features   │ │  
│ └─────────────────────┘ │
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│ Signal Controller FSM   │  State machine:
│ RED ⇄ GREEN            │  RED → [emergency] → GREEN → [5s] → RED
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│ UI Renderer (OpenCV)    │  
│ - Bounding boxes        │
│ - Labels & scores       │
│ - Signal indicator      │
│ - Alert banners         │
└─────────────────────────┘
```

### Detection Pipeline

Standard COCO-trained models don't have `ambulance` or `fire truck` classes—they label these as generic `car`, `truck`, or `bus`. This system uses a **two-layer emergency classifier**:

#### Layer 1: OCR Text Detection (Highest Priority)

Tesseract OCR scans each detected vehicle crop for emergency keywords:

| Vehicle Type | Keywords Detected |
|---|---|
| **Ambulance** | `ambulance`, `ambul`, `108`, `ems`, `emergency`, `rescue` |
| **Fire Truck** | `fire`, `fire truck`, `fire brigade`, `101` |

If any keyword matches → **instant emergency flag** (score = 0.98)

This handles Indian ambulances (TATA, Maruti) where "AMBULANCE" is printed in large text.

#### Layer 2: 9-Feature Visual Analysis (Fallback)

If OCR finds nothing, the system extracts color and structural features:

| # | Feature | Ambulance Weight | Fire Truck Weight |
|---|---|---|---|
| 1 | White body ratio | 0.18 | — |
| 2 | Near-white/grey panels | 0.15 | — |
| 3 | Red markings | 0.10 | 0.35 |
| 4 | Blue emergency lights | 0.07 | — |
| 5 | **Orange stripes** (Indian) | **0.22** | — |
| 6 | Yellow stripes | — | 0.25 |
| 7 | Edge density (Canny) | 0.10 | 0.15 |
| 8 | Brightness variance | 0.07 | 0.10 |
| 9 | Aspect ratio | 0.06 | 0.10 |
| + | Dual-zone hue analysis | 0.05 | 0.05 |

**Score ≥ threshold → Emergency Vehicle**
- Ambulance threshold: `0.30`
- Fire truck threshold: `0.35`

---

## 📁 Project Structure

```
DeepLearningProject/
│
├── main.py                  # Entry point – run this
├── config.py                # All configurable parameters
├── detector.py              # SSD MobileNetV2 / optional YOLO inference
├── emergency_classifier.py  # 9-feature + OCR + hysteresis emergency classifier
├── signal_controller.py     # Traffic signal FSM (RED ⇄ GREEN)
├── ui_renderer.py           # OpenCV drawing / HUD implementation
├── download_model.py        # One-time SSD model download helper
├── train_yolo.py            # Optional YOLO fine-tuning script
├── dataset.yaml.example     # Sample YOLO dataset config
├── tests/                   # Unit tests
│   └── test_system.py
│
├── models/                  # Auto-created; cached SavedModel
│   └── ssd_mobilenet_v2/
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

---

## ⚙️ Configuration

All parameters are defined in [config.py](config.py). Key settings:

### Detection Parameters

| Parameter | Default | Description |
|---|---|---|
| `INPUT_SIZE` | `(320, 320)` | Model input resolution (lower = faster, less accurate) |
| `CONFIDENCE_THRESHOLD` | `0.45` | Minimum MobileNet detection score (0.0–1.0) |
| `NMS_IOU_THRESHOLD` | `0.45` | IoU threshold for cross-class Non-Max Suppression |
| `VEHICLE_CLASS_IDS` | `{2, 3, 4, 6, 8}` | COCO class IDs: bicycle, car, motorcycle, bus, truck |

### Emergency Classification Thresholds

| Parameter | Default | Description |
|---|---|---|
| `EMERGENCY_SCORE_THRESHOLD` | `0.30` | Global minimum score floor for emergency classification |
| `AMBULANCE_SCORE_THRESHOLD` | `0.30` | Minimum score to classify as ambulance |
| `FIRETRUCK_SCORE_THRESHOLD` | `0.35` | Minimum score to classify as fire truck |
| `OCR_MATCH_SCORE` | `0.98` | Score assigned when OCR keyword matches |
| `OCR_HIT_TTL_FRAMES` | `10` | Frames to reuse positive OCR matches for tracked boxes |
| `OCR_MISS_TTL_FRAMES` | `2` | Frames before retrying OCR after a miss |
| `OCR_MAX_PER_FRAME` | `2` | Maximum fresh Tesseract calls per frame |
| `EMERGENCY_HOLD_FRAMES` | `4` | Frames to hold an emergency label across brief score dips |

### Color Detection Ranges (HSV)

| Color | Lower Bound | Upper Bound |
|---|---|---|
| White | `(0, 0, 200)` | `(180, 30, 255)` |
| Red | `(0, 100, 100)` + `(160, 100, 100)` | `(10, 255, 255)` + `(180, 255, 255)` |
| **Orange** | `(4, 70, 80)` | `(25, 255, 255)` |
| Blue | `(100, 150, 50)` | `(130, 255, 255)` |
| Yellow | `(20, 100, 100)` | `(30, 255, 255)` |

### Feature Weights

Ambulance classifier weights (`AMB_W_*` prefix):

| Feature | Weight |
|---|---|
| White ratio | 0.18 |
| Near-white | 0.15 |
| **Orange** (Indian ambulances) | **0.22** |
| Red markings | 0.10 |
| Blue lights | 0.07 |
| Edge density | 0.10 |
| Brightness variance | 0.07 |
| Aspect ratio | 0.06 |
| Hue split | 0.05 |

### Signal Control & Display

| Parameter | Default | Description |
|---|---|---|
| `GREEN_DURATION_SECONDS` | `5` | How long signal stays green after emergency detected |
| `SIGNAL_POSITION` | `"top-right"` | Signal indicator position (`top-right`, `top-left`, `bottom-right`, `bottom-left`) |
| `TARGET_FPS` | `30` | Target frame rate for display pacing |

### System Paths

| Parameter | Default | Notes |
|---|---|---|
| `MODELS_DIR` | `./models` | Where TF Hub models are cached (`SAVED_MODEL_PATH` inside) |
| `TESSERACT_CMD` | `/opt/homebrew/bin/tesseract` | Update for Intel Mac (`/usr/local/bin/tesseract`) or falls back to `PATH` |

---

## 🔧 Troubleshooting

| Issue | Solution |
|---|---|
| `tensorflow>=2.16.0` not found | You're using Python 3.13+. Install Python 3.12 (see [Installation](#-installation)) |
| `No module named 'pkg_resources'` | Run `pip install "setuptools<72"` |
| `tesseract: command not found` | Install Tesseract: `brew install tesseract` |
| `TesseractNotFoundError` | Update `TESSERACT_CMD` in `config.py` to your path (`which tesseract`) |
| Cannot open video source | Check webcam index or file path. Try `--source 1` for external webcam |
| Ambulance detected as car | Ensure "AMBULANCE" text is visible to camera for OCR detection |
| Low FPS (<15) | Lower `INPUT_SIZE` in `config.py` from `(320,320)` to `(224,224)` |
| Black screen on macOS | Grant camera permission: **System Settings → Privacy & Security → Camera → Terminal/Python** |
| Wrong Tesseract path (Intel Mac) | Edit `config.py`: `TESSERACT_CMD = "/usr/local/bin/tesseract"` |

### Verification Commands

```bash
# Check Python version
python --version  # Should show 3.12.x

# Verify TensorFlow installation
python -c "import tensorflow as tf; print(tf.__version__)"

# Verify OpenCV installation  
python -c "import cv2; print(cv2.__version__)"

# Verify Tesseract
tesseract --version

# Check camera access (macOS)
python -c "import cv2; cap = cv2.VideoCapture(0); print('Camera OK' if cap.isOpened() else 'Camera BLOCKED'); cap.release()"
```

---

## 🛠️ Technical Stack

| Component | Technology | Version |
|---|---|---|
| **Deep Learning Framework** | TensorFlow 2 + TensorFlow Hub | 2.20+ |
| **Object Detection Model** | SSD MobileNetV2 (COCO 2017) | Pre-trained |
| **OCR Engine** | Tesseract OCR | 5.x |
| **OCR Python Wrapper** | pytesseract | 0.3.10+ |
| **Computer Vision** | OpenCV (cv2) | 4.9+ |
| **Numerical Computing** | NumPy | 2.0+ |
| **Language** | Python | 3.12 |

### Model Details

- **Architecture**: Single Shot Detector (SSD) with MobileNetV2 backbone
- **Training Dataset**: COCO 2017 (80 object classes)
- **Input Size**: 320×320 pixels (configurable)
- **Output**: Bounding boxes, class labels, confidence scores
- **Classes Used**: Bicycle (2), Car (3), Motorcycle (4), Bus (6), Truck (8)

---

## 🚀 Future Roadmap

### Phase 2: Enhanced Detection
- [ ] Fine-tune MobileNetV2 on custom ambulance/fire-truck dataset
- [ ] Add DeepSORT multi-object tracker to eliminate flickering alerts
- [ ] Implement YOLO v8/v9 for faster inference

### Phase 3: Audio & Hardware Integration
- [ ] Audio siren detection using CNN on MFCC spectrograms
- [ ] Arduino/Raspberry Pi GPIO integration for real traffic signals
- [ ] Add support for IP cameras (RTSP streams)

### Phase 4: Scalability & Deployment
- [ ] Multi-camera support with central coordinator
- [ ] TFLite/ONNX export for edge deployment (Jetson Nano, RPi)
- [ ] Cloud deployment with REST API
- [ ] Real-time dashboard with WebSocket updates

### Phase 5: Advanced Features
- [ ] Night-vision mode with low-light enhancement
- [ ] Weather adaptation (rain, fog detection)
- [ ] License plate recognition for authorized vehicles
- [ ] Integration with city traffic management systems

---

## 📚 References

### Research Papers

- Howard, A. et al. (2019). **"Searching for MobileNetV3."** *ICCV 2019.*  
  https://arxiv.org/abs/1905.02244

- Liu, W. et al. (2016). **"SSD: Single Shot MultiBox Detector."** *ECCV 2016.*  
  https://arxiv.org/abs/1512.02325

- Smith, R. (2007). **"An Overview of the Tesseract OCR Engine."** *ICDAR 2007.*  
  https://research.google/pubs/pub35248/

### Resources

- [TensorFlow Hub](https://tfhub.dev/)
- [COCO Dataset](https://cocodataset.org/)
- [Tesseract OCR Documentation](https://tesseract-ocr.github.io/)
- [OpenCV Documentation](https://docs.opencv.org/)

---

## 📝 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) file for details.

---

## 👥 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 🙏 Acknowledgments

- TensorFlow Hub team for pre-trained models
- COCO dataset creators
- Tesseract OCR community
- OpenCV contributors

---

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**⭐ If you find this project useful, please consider giving it a star!**
