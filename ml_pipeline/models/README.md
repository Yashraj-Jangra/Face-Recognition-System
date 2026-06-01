# TFLite Model Assets

Place the exported model files here before building the app.

## Required Files

| File | Source | Size |
|---|---|---|
| `yunet.tflite` | Run `ml_pipeline/model_export/export_yunet.py` | ~370 KB |
| `mobilefacenet_int8.tflite` | Run `ml_pipeline/model_export/export_mobilefacenet.py` | ~1.9 MB |

## Setup Instructions

```bash
# 1. Export models (from project root)
cd ml_pipeline
pip install -r requirements.txt
python model_export/export_yunet.py
python model_export/export_mobilefacenet.py

# 2. Copy to Android assets
cp models/yunet.tflite                ../../android/app/src/main/assets/
cp models/mobilefacenet_int8.tflite   ../../android/app/src/main/assets/

# 3. Copy to iOS bundle  
cp models/yunet.tflite                ../../ios/FaceAuthApp/
cp models/mobilefacenet_int8.tflite   ../../ios/FaceAuthApp/
# Then drag into Xcode project → "Copy items if needed" ✓
```

## Why Not Committed?

TFLite model binaries are excluded from git (see `.gitignore`) because:
- They are derived artifacts (generated from export scripts)
- Binary blobs bloat git history
- They can be regenerated deterministically from the export scripts
- For CI/CD: cache them as build artifacts separately

## Model Licenses

- **YuNet**: MIT License (OpenCV Zoo)
- **MobileFaceNet weights**: MIT License (insightface buffalo_sc)
- **TensorFlow Lite runtime**: Apache 2.0 License
