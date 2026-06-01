"""
Export YuNet (OpenCV face detector) → TFLite FP16
====================================================
Downloads the official YuNet ONNX from OpenCV Zoo and converts to FP16 TFLite.
FP16 (not INT8) is used here because INT8 hurts detection accuracy at small faces.

Usage (run from ml_pipeline/ directory):
    python model_export/export_yunet.py

Requirements:
    pip install -r requirements.txt

Output:
    models/yunet.tflite  (~370 KB)

License: MIT (OpenCV Zoo)
"""

import pathlib
import sys
import urllib.request
import numpy as np

# ---------------------------------------------------------------------------
# Paths — always relative to this script's location so it works from any CWD
# ---------------------------------------------------------------------------
SCRIPT_DIR   = pathlib.Path(__file__).resolve().parent
ML_DIR       = SCRIPT_DIR.parent
DOWNLOAD_DIR = SCRIPT_DIR / "downloads"
MODELS_DIR   = ML_DIR / "models"

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Download YuNet ONNX from OpenCV Zoo (MIT license)
# ---------------------------------------------------------------------------
YUNET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_ONNX_URL_FALLBACK = (
    "https://github.com/opencv/opencv_zoo/raw/4.x/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)

onnx_path = DOWNLOAD_DIR / "yunet.onnx"

if not onnx_path.exists():
    print("Downloading YuNet ONNX (~450 KB) …")

    def _progress(block_num, block_size, total_size):
        if total_size > 0:
            pct = min(block_num * block_size / total_size * 100, 100)
            print(f"  {pct:.0f}%", end="\r")

    try:
        urllib.request.urlretrieve(YUNET_ONNX_URL, onnx_path, _progress)
        print(f"\nDownloaded: {onnx_path.stat().st_size / 1024:.1f} KB")
    except Exception as e:
        print(f"\nPrimary URL failed ({e}), trying fallback …")
        try:
            urllib.request.urlretrieve(YUNET_ONNX_URL_FALLBACK, onnx_path, _progress)
            print(f"\nDownloaded (fallback): {onnx_path.stat().st_size / 1024:.1f} KB")
        except Exception as e2:
            print(f"\nERROR: Both download URLs failed: {e2}")
            print("Download manually from:")
            print("  https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet")
            print(f"  Save as: {onnx_path}")
            sys.exit(1)
else:
    print(f"Using cached ONNX: {onnx_path}  ({onnx_path.stat().st_size / 1024:.1f} KB)")

# ---------------------------------------------------------------------------
# 2. ONNX → TF SavedModel (onnx-tf)
# ---------------------------------------------------------------------------
saved_model_dir = DOWNLOAD_DIR / "yunet_saved_model"

if not saved_model_dir.exists():
    print("Converting ONNX → TF SavedModel …")
    try:
        import onnx
        import onnx_tf.backend as onnx_backend
        model = onnx.load(str(onnx_path))
        tf_rep = onnx_backend.prepare(model)
        tf_rep.export_graph(str(saved_model_dir))
        print("SavedModel exported.")
    except ImportError as e:
        print(f"Missing package: {e}")
        print("Run:  pip install onnx onnx-tf")
        sys.exit(1)
    except Exception as e:
        print(f"onnx-tf conversion failed: {e}")
        print("\nTrying tf2onnx CLI fallback …")
        import subprocess
        result = subprocess.run([
            sys.executable, "-m", "tf2onnx.convert",
            "--onnx", str(onnx_path),
            "--output", str(DOWNLOAD_DIR / "yunet_verify.onnx"),
        ], capture_output=True, text=True)
        if result.returncode != 0:
            print("ERROR:", result.stderr)
            sys.exit(1)
        print(result.stdout)
else:
    print(f"SavedModel already exists at {saved_model_dir}, skipping.")

# ---------------------------------------------------------------------------
# 3. TF SavedModel → FP16 TFLite
# ---------------------------------------------------------------------------
import tensorflow as tf

out_path = MODELS_DIR / "yunet.tflite"

if not out_path.exists():
    print("Converting SavedModel → FP16 TFLite …")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()
    out_path.write_bytes(tflite_model)
    print(f"Saved: {out_path}  ({len(tflite_model) / 1024:.1f} KB)")
else:
    print(f"TFLite model already exists: {out_path}  ({out_path.stat().st_size / 1024:.1f} KB)")

# ---------------------------------------------------------------------------
# 4. Sanity-check inference
# ---------------------------------------------------------------------------
print("\nRunning sanity-check …")
interp = tf.lite.Interpreter(model_path=str(out_path))
interp.allocate_tensors()
inp = interp.get_input_details()
out_details = interp.get_output_details()

print(f"Input  shape : {inp[0]['shape']}  dtype={inp[0]['dtype'].__name__}")
print(f"Output tensors: {len(out_details)}")
for o in out_details:
    print(f"  {o['name']}  shape={o['shape']}")

print("\nYuNet FP16 TFLite export ✓")
print(f"Copy to Android: FaceAuthApp/android/app/src/main/assets/yunet.tflite")
print(f"Copy to iOS:     FaceAuthApp/ios/FaceAuthApp/yunet.tflite")
