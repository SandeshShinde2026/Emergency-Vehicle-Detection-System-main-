"""
train_yolo.py
─────────────
Fine-tune an Ultralytics YOLO model on a custom emergency vehicle dataset
(e.g., ambulance, fire_truck, car, truck, bus, motorcycle) and save weights
to models/emergency_yolo.pt for use with:

    python main.py --backend yolo --model models/emergency_yolo.pt

Prerequisites:
    pip install ultralytics

Dataset YAML format (see dataset.yaml.example):
    path: /path/to/dataset
    train: images/train
    val: images/val
    names:
      0: car
      1: truck
      2: bus
      3: motorcycle
      4: ambulance
      5: fire_truck
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO on an Emergency Vehicle dataset"
    )
    parser.add_argument(
        "--data", required=True,
        help="Path to YOLO dataset YAML (see dataset.yaml.example)."
    )
    parser.add_argument(
        "--base-model", default="yolov8n.pt",
        help="Pretrained YOLO base checkpoint (default: yolov8n.pt)."
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of training epochs (default: 50)."
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Training image size (default: 640)."
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Batch size (default: 16)."
    )
    parser.add_argument(
        "--device", default="",
        help="Device to train on: '', 'mps' (Apple Silicon), '0' (CUDA), or 'cpu'."
    )
    parser.add_argument(
        "--output", default=config.YOLO_MODEL_PATH,
        help=f"Destination for best trained weights (default: {config.YOLO_MODEL_PATH})."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 'ultralytics' is not installed. Run: pip install ultralytics")
        sys.exit(1)

    if not os.path.exists(args.data):
        print(f"[ERROR] Dataset config not found: {args.data}")
        sys.exit(1)

    print(f"[train_yolo] Starting training from {args.base_model} on {args.data} …")
    model = YOLO(args.base_model)

    train_kwargs = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": os.path.join(config.BASE_DIR, "runs"),
        "name": "emergency_yolo",
        "exist_ok": True,
    }
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)

    save_dir = getattr(results, "save_dir", None)
    best_weights = os.path.join(str(save_dir), "weights", "best.pt") if save_dir else ""
    if best_weights and os.path.exists(best_weights):
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        shutil.copy2(best_weights, args.output)
        print(f"[train_yolo] Saved best weights to: {args.output}")
        print(f"[train_yolo] Run with: python main.py --backend yolo --model {args.output}")
    else:
        print("[train_yolo] Training finished. Locate weights/best.pt under runs/emergency_yolo/.")


if __name__ == "__main__":
    main()
