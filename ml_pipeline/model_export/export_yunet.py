"""
Export YuNet (OpenCV face detector) → TFLite FP16
====================================================
Downloads YuNet ONNX from OpenCV Zoo and converts via onnx2tf → FP16 TFLite.
FP16 used (not INT8) because INT8 hurts small-face detection accuracy.

Usage (run from ANY directory — paths are script-relative):
    python ml_pipeline/model_export/export_yunet.py
    # or from ml_pipeline/:
    python model_export/export_yunet.py

Requirements:
    pip install -r requirements.txt

Output:
    ml_pipeline/models/yunet.tflite  (~370 KB)

License: MIT (OpenCV Zoo)
"""

import pathlib
import sys
import urllib.request
import numpy as np

# Patch onnx2tf BEFORE calling convert() to bypass its GitHub test-data download.
# onnx2tf.py imports `download_test_image_data` by name, so we must patch
# the reference in the onnx2tf.onnx2tf module namespace (not the source module).
def _patch_onnx2tf_test_download():
    try:
        import onnx2tf.onnx2tf as _m
        _m.download_test_image_data = lambda: np.zeros((1, 3, 640, 640), dtype=np.float32)
    except Exception:
        pass

# ── Paths (always relative to this file — works from any CWD) ──────────────
SCRIPT_DIR   = pathlib.Path(__file__).resolve().parent
ML_DIR       = SCRIPT_DIR.parent
DOWNLOAD_DIR = SCRIPT_DIR / "downloads"
MODELS_DIR   = ML_DIR / "models"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

OUT_PATH = MODELS_DIR / "yunet.tflite"

if OUT_PATH.exists():
    print(f"Model already exists: {OUT_PATH}  ({OUT_PATH.stat().st_size / 1024:.0f} KB)")
    print("Delete it to force re-export. Exiting.")
    sys.exit(0)

# ── Step 1: Download YuNet ONNX from OpenCV Zoo ────────────────────────────
print("=" * 60)
print("Step 1/4 — Downloading YuNet ONNX")
print("=" * 60)

YUNET_URLS = [
    # primary
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    # fallback branch name
    "https://github.com/opencv/opencv_zoo/raw/master/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    # direct release URL
    "https://github.com/opencv/opencv_zoo/releases/download/v1.0.0/face_detection_yunet_2023mar.onnx",
]

onnx_path = DOWNLOAD_DIR / "yunet.onnx"

if not onnx_path.exists():
    def _progress(block_num, block_size, total_size):
        if total_size > 0:
            pct = min(block_num * block_size / total_size * 100, 100)
            print(f"  {pct:.0f}%  ({min(block_num*block_size, total_size)/1024:.0f} KB)", end="\r")

    downloaded = False
    for i, url in enumerate(YUNET_URLS, 1):
        try:
            print(f"Trying URL {i}/{len(YUNET_URLS)}: {url.split('/')[-1]} …")
            urllib.request.urlretrieve(url, onnx_path, _progress)
            print(f"\nDownloaded: {onnx_path.stat().st_size / 1024:.1f} KB")
            downloaded = True
            break
        except Exception as e:
            print(f"\n  Failed: {e}")
            if onnx_path.exists():
                onnx_path.unlink()  # remove partial download

    if not downloaded:
        print("\nERROR: All download URLs failed.")
        print("Download manually from:")
        print("  https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet")
        print(f"  Place the .onnx file at: {onnx_path}")
        sys.exit(1)
else:
    print(f"Using cached ONNX: {onnx_path}  ({onnx_path.stat().st_size / 1024:.1f} KB)")

# ── Step 2: ONNX → TF SavedModel via onnx2tf ──────────────────────────────
print("\n" + "=" * 60)
print("Step 2/4 — ONNX → TF SavedModel (onnx2tf)")
print("=" * 60)

saved_model_dir = DOWNLOAD_DIR / "yunet_saved_model"
saved_model_pb  = saved_model_dir / "saved_model.pb"

if saved_model_dir.exists() and not saved_model_pb.exists():
    # Partial/empty directory from a previously failed run — clean it up
    import shutil
    print("Removing partial SavedModel directory from a failed previous run...")
    shutil.rmtree(saved_model_dir)

if not saved_model_pb.exists():
    try:
        import onnx2tf
    except ImportError:
        print("ERROR: onnx2tf not installed. Run:  pip install onnx2tf")
        sys.exit(1)

    _patch_onnx2tf_test_download()   # bypass GitHub .npy download
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(saved_model_dir),
        non_verbose=False,
    )
    print(f"SavedModel written to: {saved_model_dir}")
else:
    print(f"SavedModel already at {saved_model_dir}, skipping.")

# ── Step 3: Use onnx2tf's built-in TFLite output ─────────────────────────────
# onnx2tf generates TFLite files directly as part of convert() — no need to
# run TFLiteConverter.from_saved_model() (which fails on onnx2tf SavedModels
# because they lack TF serving signatures).
print("\n" + "=" * 60)
print("Step 3/4 — Copy onnx2tf FP16 TFLite output")
print("=" * 60)

import shutil

tflite_candidates = list(saved_model_dir.glob("*float16*.tflite"))
if not tflite_candidates:
    tflite_candidates = list(saved_model_dir.glob("*.tflite"))

if not tflite_candidates:
    print(f"ERROR: No .tflite file found in {saved_model_dir}")
    print("Files found:")
    for f in saved_model_dir.iterdir():
        print(f"  {f.name}")
    sys.exit(1)

src = tflite_candidates[0]
shutil.copy2(src, OUT_PATH)
print(f"Copied: {src.name} -> {OUT_PATH}  ({OUT_PATH.stat().st_size / 1024:.1f} KB)")

# ── Step 4: Sanity check ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 4/4 — Sanity check inference")
print("=" * 60)

import tensorflow as tf

interp = tf.lite.Interpreter(model_path=str(OUT_PATH))
interp.allocate_tensors()
inp_details = interp.get_input_details()
out_details = interp.get_output_details()

print(f"Input tensors  : {len(inp_details)}")
for d in inp_details:
    print(f"  {d['name']}  shape={d['shape']}  dtype={d['dtype'].__name__}")

print(f"Output tensors : {len(out_details)}")
for d in out_details:
    print(f"  {d['name']}  shape={d['shape']}  dtype={d['dtype'].__name__}")

# Feed a black frame — should run without error (no face, zero detections)
inp = inp_details[0]
dummy = np.zeros(inp["shape"], dtype=inp["dtype"])
interp.set_tensor(inp["index"], dummy)
interp.invoke()
print("Inference ran without error - OK")

print("\nYuNet FP16 TFLite export complete!")
print(f"    Model : {OUT_PATH}")
print(f"\nNext steps:")
print(f"  Copy to Android: FaceAuthApp/android/app/src/main/assets/")
print(f"  Copy to iOS:     FaceAuthApp/ios/FaceAuthApp/")
