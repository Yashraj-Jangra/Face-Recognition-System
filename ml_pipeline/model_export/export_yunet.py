"""
Export YuNet (OpenCV face detector) → TFLite
=============================================
YuNet is a lightweight face detector with 5-point landmark output.
We download the official ONNX from OpenCV Zoo and convert to TFLite.

Requirements:
    pip install tensorflow onnx onnx-tf numpy opencv-python

Output:
    ../models/yunet.tflite  (~370 KB)

License: MIT (OpenCV Zoo)
"""

import pathlib, urllib.request, subprocess, sys
import numpy as np

MODELS_DIR   = pathlib.Path(__file__).parent.parent / "models"
DOWNLOAD_DIR = pathlib.Path(__file__).parent / "downloads"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1.  Download YuNet ONNX from OpenCV Zoo
# ---------------------------------------------------------------------------
YUNET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
onnx_path = DOWNLOAD_DIR / "yunet.onnx"
if not onnx_path.exists():
    print("Downloading YuNet ONNX …")
    urllib.request.urlretrieve(YUNET_ONNX_URL, onnx_path)
    print(f"Downloaded: {onnx_path.stat().st_size / 1024:.1f} KB")

# ---------------------------------------------------------------------------
# 2.  ONNX → TF SavedModel (onnx-tf)
# ---------------------------------------------------------------------------
saved_model_dir = DOWNLOAD_DIR / "yunet_saved_model"
if not saved_model_dir.exists():
    print("Converting ONNX → TF SavedModel …")
    subprocess.run([
        sys.executable, "-c",
        f"""
import onnx, onnx_tf
model = onnx.load(r'{onnx_path}')
tf_rep = onnx_tf.backend.prepare(model)
tf_rep.export_graph(r'{saved_model_dir}')
print('SavedModel exported.')
"""
    ], check=True)

# ---------------------------------------------------------------------------
# 3.  TF SavedModel → FP16 TFLite (INT8 hurts detection accuracy)
# ---------------------------------------------------------------------------
import tensorflow as tf

print("Converting SavedModel → FP16 TFLite …")
converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]

tflite_model = converter.convert()

out_path = MODELS_DIR / "yunet.tflite"
out_path.write_bytes(tflite_model)
print(f"Saved: {out_path}  ({len(tflite_model) / 1024:.1f} KB)")

# ---------------------------------------------------------------------------
# 4.  Quick sanity-check
# ---------------------------------------------------------------------------
interp = tf.lite.Interpreter(model_path=str(out_path))
interp.allocate_tensors()
inp = interp.get_input_details()
out = interp.get_output_details()
print(f"Input  shape : {inp[0]['shape']}")
print(f"Output tensors: {[o['name'] for o in out]}")
print("YuNet FP16 TFLite export ✓")
