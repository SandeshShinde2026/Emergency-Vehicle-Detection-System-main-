"""
download_model.py
─────────────────
Standalone script to pre-download the SSD MobileNetV2 model from
TensorFlow Hub and save it as a local SavedModel so that the main
application can load it offline.

Run once before launching main.py:
    python download_model.py
"""

import os
import sys

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tensorflow as tf
import tensorflow_hub as hub

import config


def main() -> None:
    local_path = config.SAVED_MODEL_PATH

    if os.path.isdir(local_path):
        print(f"[download_model] Model already exists at:\n  {local_path}")
        print("[download_model] Delete that directory to force a fresh download.")
        return

    print("[download_model] Downloading SSD MobileNetV2 from TF Hub …")
    print(f"  URL : {config.TF_HUB_MODEL_URL}")
    print("  This may take a few minutes depending on your connection.\n")

    os.makedirs(config.MODELS_DIR, exist_ok=True)

    model = hub.load(config.TF_HUB_MODEL_URL)

    print(f"\n[download_model] Saving to {local_path} …")
    tf.saved_model.save(model, local_path)

    size_mb = _dir_size_mb(local_path)
    print(f"[download_model] Done!  Model size: {size_mb:.1f} MB")


def _dir_size_mb(path: str) -> float:
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total / (1024 * 1024)


if __name__ == "__main__":
    main()
