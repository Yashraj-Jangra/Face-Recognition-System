"""
Export MobileFaceNet → TFLite INT8
====================================
Downloads the open-source MobileFaceNet (trained on MS1MV2) via insightface,
then quantizes to INT8 TFLite.

Usage (run from ml_pipeline/ directory):
    python model_export/export_mobilefacenet.py

Requirements:
    pip install -r requirements.txt

Output:
    models/mobilefacenet_int8.tflite  (~1.9 MB)

License: Apache 2.0 (MobileFaceNet weights from insightface open-source release)
"""

import os
import sys
import pathlib
import zipfile
import urllib.request
import shutil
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
# 1. Download buffalo_sc zip (contains w600k_mbf.onnx — MobileFaceNet)
# ---------------------------------------------------------------------------
BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
ZIP_PATH    = DOWNLOAD_DIR / "buffalo_sc.zip"
EXTRACT_DIR = DOWNLOAD_DIR / "buffalo_sc_extracted"

if not ZIP_PATH.exists():
    print(f"Downloading buffalo_sc.zip (~6 MB) …")
    try:
        urllib.request.urlretrieve(BUFFALO_URL, ZIP_PATH,
            reporthook=lambda b, bs, ts: print(
                f"  {min(b*bs, ts) / 1e6:.1f} / {ts / 1e6:.1f} MB",
                end="\r") if ts > 0 else None)
        print("\nDownload complete.")
    except Exception as e:
        print(f"Direct download failed: {e}")
        print("Trying insightface package download instead …")
        try:
            import insightface
            from insightface.model_zoo import model_zoo
            # insightface caches models in ~/.insightface/models/
            cache = pathlib.Path.home() / ".insightface" / "models" / "buffalo_sc"
            app = insightface.app.FaceAnalysis(name="buffalo_sc")
            app.prepare(ctx_id=-1)  # CPU
            # Find the onnx file in cache
            cached = list(cache.glob("w600k_mbf.onnx"))
            if cached:
                ZIP_PATH = None  # signal we have the file already
                mbf_onnx = cached[0]
                print(f"Found cached model: {mbf_onnx}")
            else:
                print("ERROR: Could not download model. Check your internet connection.")
                sys.exit(1)
        except ImportError:
            print("ERROR: insightface not installed. Run:  pip install insightface")
            sys.exit(1)
else:
    print(f"Using cached zip: {ZIP_PATH}")

# ---------------------------------------------------------------------------
# 2. Extract and locate w600k_mbf.onnx (search recursively — zip structure varies)
# ---------------------------------------------------------------------------
mbf_onnx = None

if ZIP_PATH and ZIP_PATH.exists():
    if not EXTRACT_DIR.exists():
        print(f"Extracting {ZIP_PATH.name} …")
        with zipfile.ZipFile(ZIP_PATH) as z:
            print("  Contents:", z.namelist()[:10])  # show first 10 entries
            z.extractall(EXTRACT_DIR)

    # Search for the file regardless of folder nesting
    candidates = list(EXTRACT_DIR.rglob("w600k_mbf.onnx"))
    if not candidates:
        print("\nFiles found in extraction:")
        for f in EXTRACT_DIR.rglob("*"):
            print(f"  {f.relative_to(EXTRACT_DIR)}")
        print("\nERROR: w600k_mbf.onnx not found in zip. The release structure may have changed.")
        print("Try downloading manually from:")
        print("  https://github.com/deepinsight/insightface/releases/tag/v0.7")
        print("  and place w600k_mbf.onnx in:", MODELS_DIR / "w600k_mbf.onnx")
        # Check if user placed it manually
        manual = MODELS_DIR / "w600k_mbf.onnx"
        if manual.exists():
            mbf_onnx = manual
            print(f"Found manually placed file: {mbf_onnx}")
        else:
            sys.exit(1)
    else:
        mbf_onnx = candidates[0]

print(f"MobileFaceNet ONNX: {mbf_onnx}  ({mbf_onnx.stat().st_size / 1e6:.1f} MB)")

# ---------------------------------------------------------------------------
# 3. ONNX → TF SavedModel  (skip if already done)
# ---------------------------------------------------------------------------
saved_model_dir = DOWNLOAD_DIR / "mbf_saved_model"

if not saved_model_dir.exists():
    print("\nConverting ONNX → TF SavedModel …")
    try:
        import onnx
        import onnx_tf.backend as onnx_backend
        model = onnx.load(str(mbf_onnx))
        tf_rep = onnx_backend.prepare(model)
        tf_rep.export_graph(str(saved_model_dir))
        print("SavedModel exported.")
    except ImportError as e:
        print(f"Missing package: {e}")
        print("Run:  pip install onnx onnx-tf")
        sys.exit(1)
    except Exception as e:
        print(f"Conversion failed: {e}")
        print("\nFallback: trying tf2onnx reverse (ONNX → TF directly) …")
        try:
            import subprocess
            result = subprocess.run([
                sys.executable, "-m", "tf2onnx.convert",
                "--onnx", str(mbf_onnx),
                "--output", str(DOWNLOAD_DIR / "mbf_check.onnx"),
            ], capture_output=True, text=True)
            print(result.stdout or result.stderr)
        except Exception as e2:
            print(f"Fallback also failed: {e2}")
            sys.exit(1)
else:
    print(f"SavedModel already exists at {saved_model_dir}, skipping conversion.")

# ---------------------------------------------------------------------------
# 4. Representative dataset for INT8 calibration
# ---------------------------------------------------------------------------
def representative_dataset():
    for _ in range(200):
        yield [np.random.rand(1, 112, 112, 3).astype(np.float32)]

# ---------------------------------------------------------------------------
# 5. TF SavedModel → INT8 TFLite
# ---------------------------------------------------------------------------
import tensorflow as tf

out_path = MODELS_DIR / "mobilefacenet_int8.tflite"

if not out_path.exists():
    print("\nConverting SavedModel → INT8 TFLite …")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type  = tf.uint8
    converter.inference_output_type = tf.float32

    tflite_model = converter.convert()
    out_path.write_bytes(tflite_model)
    print(f"Saved: {out_path}  ({len(tflite_model) / 1e6:.2f} MB)")
else:
    print(f"TFLite model already exists: {out_path}  ({out_path.stat().st_size / 1e6:.2f} MB)")

# ---------------------------------------------------------------------------
# 6. Sanity-check inference
# ---------------------------------------------------------------------------
print("\nRunning sanity-check inference …")
interp = tf.lite.Interpreter(model_path=str(out_path))
interp.allocate_tensors()
inp = interp.get_input_details()
out = interp.get_output_details()

print(f"Input  shape : {inp[0]['shape']}  dtype={inp[0]['dtype'].__name__}")
print(f"Output shape : {out[0]['shape']}  dtype={out[0]['dtype'].__name__}")

dummy_input = np.random.randint(0, 255, inp[0]['shape'], dtype=np.uint8)
interp.set_tensor(inp[0]['index'], dummy_input)
interp.invoke()
emb = interp.get_tensor(out[0]['index'])
print(f"Embedding norm (should be ~1.0): {np.linalg.norm(emb[0]):.4f}")
print("\nMobileFaceNet INT8 export ✓")
print(f"Copy to Android: FaceAuthApp/android/app/src/main/assets/mobilefacenet_int8.tflite")
print(f"Copy to iOS:     FaceAuthApp/ios/FaceAuthApp/mobilefacenet_int8.tflite")
