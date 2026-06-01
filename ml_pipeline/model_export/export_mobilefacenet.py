"""
Export MobileFaceNet → TFLite INT8
====================================
Downloads the open-source MobileFaceNet (trained on MS1MV2) checkpoint,
converts to TensorFlow SavedModel, then quantizes to INT8 TFLite.

Requirements:
    pip install tensorflow onnx onnx-tf tf2onnx gdown numpy pillow

Output:
    ../models/mobilefacenet_int8.tflite  (~1.9 MB)

License: Apache 2.0 (MobileFaceNet weights from insightface open-source release)
"""

import os
import pathlib
import numpy as np

# ---------------------------------------------------------------------------
# 1.  Download pre-trained MobileFaceNet ONNX (insightface open weights)
# ---------------------------------------------------------------------------
ONNX_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
# buffalo_sc contains scrfd_500m_kps.onnx + w600k_mbf.onnx  (MobileFaceNet)

import urllib.request, zipfile, shutil

DOWNLOAD_DIR = pathlib.Path(__file__).parent / "downloads"
MODELS_DIR   = pathlib.Path(__file__).parent.parent / "models"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

zip_path = DOWNLOAD_DIR / "buffalo_sc.zip"
if not zip_path.exists():
    print("Downloading buffalo_sc (MobileFaceNet) weights …")
    urllib.request.urlretrieve(ONNX_URL, zip_path)
    print("Download complete.")

with zipfile.ZipFile(zip_path) as z:
    z.extractall(DOWNLOAD_DIR)

mbf_onnx = DOWNLOAD_DIR / "buffalo_sc" / "w600k_mbf.onnx"
print(f"MobileFaceNet ONNX: {mbf_onnx}  ({mbf_onnx.stat().st_size / 1e6:.1f} MB)")

# ---------------------------------------------------------------------------
# 2.  ONNX → TensorFlow SavedModel
# ---------------------------------------------------------------------------
import subprocess, sys

saved_model_dir = DOWNLOAD_DIR / "mbf_saved_model"
if not saved_model_dir.exists():
    print("Converting ONNX → TF SavedModel …")
    subprocess.run([
        sys.executable, "-m", "tf2onnx.convert",
        "--onnx", str(mbf_onnx),
        "--output", str(DOWNLOAD_DIR / "mbf_check.onnx"),
    ], check=True)
    # Use onnx-tf for the actual conversion
    subprocess.run([
        sys.executable, "-c",
        f"""
import onnx, onnx_tf
model = onnx.load(r'{mbf_onnx}')
tf_rep = onnx_tf.backend.prepare(model)
tf_rep.export_graph(r'{saved_model_dir}')
print('SavedModel exported.')
"""
    ], check=True)

# ---------------------------------------------------------------------------
# 3.  Representative dataset for INT8 calibration (synthetic faces)
# ---------------------------------------------------------------------------
def representative_dataset():
    for _ in range(200):
        # Random 112×112 RGB face crop (calibration only — does not affect weights)
        yield [np.random.rand(1, 112, 112, 3).astype(np.float32)]

# ---------------------------------------------------------------------------
# 4.  TF SavedModel → INT8 TFLite
# ---------------------------------------------------------------------------
import tensorflow as tf

print("Converting SavedModel → INT8 TFLite …")
converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.uint8
converter.inference_output_type = tf.float32   # keep embeddings in float32

tflite_model = converter.convert()

out_path = MODELS_DIR / "mobilefacenet_int8.tflite"
out_path.write_bytes(tflite_model)
print(f"Saved: {out_path}  ({len(tflite_model) / 1e6:.2f} MB)")

# ---------------------------------------------------------------------------
# 5.  Quick sanity-check: run one inference
# ---------------------------------------------------------------------------
interp = tf.lite.Interpreter(model_path=str(out_path))
interp.allocate_tensors()
inp = interp.get_input_details()
out = interp.get_output_details()
print(f"Input  shape : {inp[0]['shape']}  dtype={inp[0]['dtype']}")
print(f"Output shape : {out[0]['shape']}  dtype={out[0]['dtype']}")

dummy = np.random.randint(0, 255, inp[0]['shape'], dtype=np.uint8)
interp.set_tensor(inp[0]['index'], dummy)
interp.invoke()
emb = interp.get_tensor(out[0]['index'])
print(f"Embedding vector (first 8 dims): {emb[0, :8]}")
print("MobileFaceNet INT8 export ✓")
