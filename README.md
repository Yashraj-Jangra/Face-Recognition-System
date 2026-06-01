# FaceAuth — Offline Biometric Attendance System

> **Secure, offline-first facial recognition + liveness detection for React Native**  
> Submission for the Datalake 3.0 Hackathon · Due: 05 June 2026

---

## What It Does

FaceAuth enables field personnel to authenticate attendance using facial recognition **with zero internet connectivity**. It works on standard mid-range Android and iOS devices (3 GB RAM minimum).

| Feature | Detail |
|---|---|
| **Face Detection** | YuNet (FP16 TFLite) — 370 KB |
| **Face Recognition** | MobileFaceNet INT8 — 1.9 MB |
| **Liveness** | Passive EAR blink + Active challenge (blink/smile/turn) |
| **Anti-Spoof** | Texture variance + motion parallax check |
| **Storage** | AES-256-GCM encrypted SQLite (no raw photos) |
| **Sync** | WatermelonDB queue → AWS DynamoDB + S3 on reconnect |
| **Total Model Size** | ~6.5 MB (target: ≤20 MB ✅) |
| **Latency** | <500 ms on Snapdragon 680 class devices ✅ |
| **Accuracy** | MobileFaceNet: 99.28% LFW · YuNet: 94.8% WiderFace ✅ |

---

## Project Structure

```
Face Recognition System/
├── FaceAuthApp/                    ← React Native application
│   ├── android/                    ← Android native code
│   │   └── app/src/main/java/com/datalake/faceauth/
│   │       ├── FaceRecognitionModule.kt    ← TFLite runner (Kotlin)
│   │       └── FaceRecognitionPackage.kt   ← RN package registration
│   ├── ios/FaceAuthApp/
│   │   ├── FaceRecognitionModule.swift     ← TFLite runner (Swift)
│   │   └── FaceRecognitionModule.m         ← ObjC bridge header
│   └── src/
│       ├── native/FaceRecognitionModule.ts ← JS ↔ Native bridge
│       ├── services/
│       │   ├── EmbeddingDB.ts              ← SQLite face store (encrypted)
│       │   ├── SyncQueue.ts                ← WatermelonDB offline queue
│       │   ├── AWSSync.ts                  ← Upload on reconnect
│       │   └── schema.ts                   ← DB schema
│       ├── utils/
│       │   ├── livenessChecker.ts          ← EAR + pose + texture
│       │   ├── cosineDistance.ts           ← Embedding comparison
│       │   └── crypto.ts                   ← AES-256-GCM key management
│       └── screens/
│           ├── HomeScreen.tsx              ← Dashboard
│           ├── EnrollScreen.tsx            ← Face registration flow
│           ├── VerifyScreen.tsx            ← Live verification + liveness
│           └── SyncScreen.tsx              ← Queue manager
└── ml_pipeline/                    ← Python model export scripts
    ├── model_export/
    │   ├── export_mobilefacenet.py         ← Export + INT8 quantize MBF
    │   └── export_yunet.py                 ← Export YuNet FP16 TFLite
    └── benchmarks/
        └── benchmark_runner.py             ← Latency + size benchmarks
```

---

## Quick Start

### Prerequisites
- Node.js 18+, npm 9+
- Android Studio (for Android) / Xcode 14+ (for iOS)
- Python 3.10+ (for model export only)

### 1. Install JS dependencies
```bash
cd FaceAuthApp
npm install
```

### 2. Export ML models
```bash
cd ml_pipeline
pip install -r requirements.txt
python model_export/export_yunet.py
python model_export/export_mobilefacenet.py
# Copy outputs to android assets and iOS bundle:
cp models/yunet.tflite ../FaceAuthApp/android/app/src/main/assets/
cp models/mobilefacenet_int8.tflite ../FaceAuthApp/android/app/src/main/assets/
cp models/*.tflite ../FaceAuthApp/ios/FaceAuthApp/
```

### 3. Android
```bash
# Make sure an Android device/emulator is connected
cd FaceAuthApp
npx react-native run-android
```

### 4. iOS
```bash
cd FaceAuthApp/ios
pod install
cd ..
npx react-native run-ios
```

---

## Environment Variables

Create `FaceAuthApp/.env`:
```env
AWS_REGION=ap-south-1
AWS_BUCKET_NAME=datalake-faceauth-embeddings
AWS_DYNAMO_TABLE=faceauth-attendance
AWS_ACCESS_KEY_ID=your_key_here
AWS_SECRET_ACCESS_KEY=your_secret_here
```

> **Note:** In production, replace static credentials with AWS Cognito Identity Pool federated credentials — no secrets on-device.

---

## Running Benchmarks
```bash
cd ml_pipeline
python benchmarks/benchmark_runner.py
```

---

## License

All dependencies are open-source (Apache 2.0 / MIT / BSD). No commercial licenses required.

| Component | License |
|---|---|
| MobileFaceNet weights (insightface) | MIT |
| YuNet (OpenCV Zoo) | MIT |
| TensorFlow Lite | Apache 2.0 |
| React Native | MIT |
| WatermelonDB | MIT |
| All other JS packages | MIT / Apache 2.0 |
