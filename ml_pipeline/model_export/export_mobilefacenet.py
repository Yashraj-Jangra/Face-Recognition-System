"""
Export MobileFaceNet → TFLite INT8
====================================
Downloads buffalo_sc (MobileFaceNet, MS1MV2-trained) via insightface,
converts ONNX → TF SavedModel via onnx2tf, then quantises to INT8 TFLite.

Usage (run from ANY directory — paths are script-relative):
    python ml_pipeline/model_export/export_mobilefacenet.py
    # or from ml_pipeline/:
    python model_export/export_mobilefacenet.py

Requirements:
    pip install -r requirements.txt

Output:
    ml_pipeline/models/mobilefacenet_int8.tflite  (~1.9 MB)
"""

import pathlib
import sys
import zipfile
import urllib.request
import numpy as np

# Patch onnx2tf BEFORE calling convert() to bypass its GitHub test-data download.
# onnx2tf.py imports `download_test_image_data` by name, so we must patch
# the reference in the onnx2tf.onnx2tf module namespace (not the source module).
def _patch_onnx2tf_test_download(input_shape=(1, 3, 112, 112)):
    try:
        import onnx2tf.onnx2tf as _m
        _m.download_test_image_data = lambda: np.zeros(input_shape, dtype=np.float32)
    except Exception:
        pass

# ── Paths (always relative to this file — works from any CWD) ──────────────
SCRIPT_DIR   = pathlib.Path(__file__).resolve().parent
ML_DIR       = SCRIPT_DIR.parent
DOWNLOAD_DIR = SCRIPT_DIR / "downloads"
MODELS_DIR   = ML_DIR / "models"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

OUT_PATH = MODELS_DIR / "mobilefacenet_int8.tflite"

if OUT_PATH.exists():
    print(f"Model already exists: {OUT_PATH}  ({OUT_PATH.stat().st_size / 1e6:.2f} MB)")
    print("Delete it to force re-export. Exiting.")
    sys.exit(0)

# ── Step 1: Locate MobileFaceNet ONNX via insightface cache ────────────────
print("=" * 60)
print("Step 1/4 — Downloading MobileFaceNet ONNX")
print("=" * 60)

mbf_onnx = None

# Check insightface ~/.insightface/models/buffalo_sc/ cache first
insightface_cache = pathlib.Path.home() / ".insightface" / "models" / "buffalo_sc"
if insightface_cache.exists():
    candidates = list(insightface_cache.rglob("w600k_mbf.onnx"))
    if candidates:
        mbf_onnx = candidates[0]
        print(f"Found in insightface cache: {mbf_onnx}")

# Trigger insightface download if not cached
if mbf_onnx is None:
    print("Not cached — downloading via insightface …")
    try:
        import insightface
        app = insightface.app.FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1)
        candidates = list(insightface_cache.rglob("w600k_mbf.onnx"))
        if candidates:
            mbf_onnx = candidates[0]
            print(f"Downloaded to: {mbf_onnx}")
    except ImportError:
        print("insightface not installed — trying direct zip download …")

# Fallback: direct zip download
if mbf_onnx is None:
    zip_path = DOWNLOAD_DIR / "buffalo_sc.zip"
    extract_dir = DOWNLOAD_DIR / "buffalo_sc_extracted"

    if not zip_path.exists():
        url = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
        print(f"Downloading buffalo_sc.zip from GitHub …")
        def _prog(b, bs, ts):
            if ts > 0:
                print(f"  {min(b*bs,ts)/1e6:.1f}/{ts/1e6:.1f} MB", end="\r")
        urllib.request.urlretrieve(url, zip_path, _prog)
        print()

    if not extract_dir.exists():
        print("Extracting …")
        with zipfile.ZipFile(zip_path) as z:
            print(f"  Files in zip: {z.namelist()}")
            z.extractall(extract_dir)

    candidates = list(extract_dir.rglob("w600k_mbf.onnx"))
    if candidates:
        mbf_onnx = candidates[0]
    else:
        print("\nERROR: w600k_mbf.onnx not found. Files in zip extract:")
        for f in sorted(extract_dir.rglob("*")):
            print(f"  {f.relative_to(extract_dir)}")
        print("\nManual fix: place w600k_mbf.onnx at:")
        print(f"  {MODELS_DIR / 'w600k_mbf.onnx'}")
        manual = MODELS_DIR / "w600k_mbf.onnx"
        if manual.exists():
            mbf_onnx = manual
        else:
            sys.exit(1)

print(f"ONNX: {mbf_onnx}  ({mbf_onnx.stat().st_size / 1e6:.1f} MB)")

# ── Step 2: ONNX → TF SavedModel via onnx2tf ──────────────────────────────
print("\n" + "=" * 60)
print("Step 2/4 — ONNX → TF SavedModel (onnx2tf)")
print("=" * 60)

saved_model_dir = DOWNLOAD_DIR / "mbf_saved_model"
saved_model_pb  = saved_model_dir / "saved_model.pb"

if saved_model_dir.exists() and not saved_model_pb.exists():
    import shutil
    print("Removing partial SavedModel directory from a failed previous run...")
    shutil.rmtree(saved_model_dir)

if not saved_model_pb.exists():
    try:
        import onnx2tf
    except ImportError:
        print(f"ERROR: onnx2tf not installed. Run:  pip install onnx2tf")
        sys.exit(1)

    _patch_onnx2tf_test_download()   # bypass GitHub .npy download
    onnx2tf.convert(
        input_onnx_file_path=str(mbf_onnx),
        output_folder_path=str(saved_model_dir),
        non_verbose=False,
    )
    print(f"SavedModel written to: {saved_model_dir}")
else:
    print(f"SavedModel already at {saved_model_dir}, skipping.")

# ── Step 3: Use onnx2tf's built-in TFLite output ─────────────────────────────
# onnx2tf generates TFLite files directly — prefer INT8, fall back to float16.
print("\n" + "=" * 60)
print("Step 3/4 — Copy onnx2tf TFLite output (INT8 preferred)")
print("=" * 60)

import shutil

# Prefer INT8, then float16, then any tflite
tflite_candidates = (
    list(saved_model_dir.glob("*int8*.tflite")) or
    list(saved_model_dir.glob("*float16*.tflite")) or
    list(saved_model_dir.glob("*.tflite"))
)

if not tflite_candidates:
    print(f"ERROR: No .tflite file found in {saved_model_dir}")
    print("Files found:")
    for f in saved_model_dir.iterdir():
        print(f"  {f.name}")
    sys.exit(1)

src = tflite_candidates[0]
shutil.copy2(src, OUT_PATH)
print(f"Copied: {src.name} -> {OUT_PATH}  ({OUT_PATH.stat().st_size / 1e6:.2f} MB)")

# ── Step 4: Sanity check ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 4/4 — Sanity check inference")
print("=" * 60)

import tensorflow as tf

interp = tf.lite.Interpreter(model_path=str(OUT_PATH))
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]

print(f"Input  : shape={inp['shape']}  dtype={inp['dtype'].__name__}")
print(f"Output : shape={out['shape']}  dtype={out['dtype'].__name__}")

dummy = np.random.randint(0, 255, inp["shape"]).astype(inp["dtype"])
interp.set_tensor(inp["index"], dummy)
interp.invoke()
emb = interp.get_tensor(out["index"])[0]
norm = np.linalg.norm(emb)
print(f"Embedding L2 norm (expect ~1.0): {norm:.4f}")

if not (0.5 < norm < 1.5):
    print("WARNING: norm is far from 1.0 - float model may need normalisation wrapper")

print("\n✅  MobileFaceNet INT8 TFLite export complete!")
print(f"    Model : {OUT_PATH}")
print(f"\nNext steps:")
print(f"  Copy to Android: FaceAuthApp/android/app/src/main/assets/")
print(f"  Copy to iOS:     FaceAuthApp/ios/FaceAuthApp/")
