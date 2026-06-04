# FaceAuth — Project Progress Tracker

_Last updated: 2026-06-03 (Session 4)_

---

## ✅ What's Done (This Session — Session 4)

### UI Refinements (COMPLETE)
- [x] **React Native Reanimated migration** — Replaced `Animated` with `react-native-reanimated` across `HomeScreen`, `EnrollScreen`, and `VerifyScreen` for a smoother, 60fps liveness overlay and UI animations running on the UI thread.

---

## ✅ Done in Previous Sessions (Session 3)

### App Checks & Build Validation (COMPLETE)
- [x] **MobileFaceNet L2 norm** — natively implemented in `FaceRecognitionModule.kt` and `FaceRecognitionModule.swift` to normalize embedding float arrays prior to cosine distance comparison.
- [x] Updated JS files from `128-dimensional` to `512-dimensional` to match correct MobileFaceNet embedding sizes.
- [x] **TypeScript compiler check** — fixed missing `Camera` types, node built-in types (process, buffer, crypto) by adding `buffer`, `@types/node` and `@types/react-native-sqlite-storage`, polyfilling Web Crypto with `react-native-quick-crypto`, and properly defining experimentalDecorators in `tsconfig.json`. Build runs with 0 errors via `npx tsc --noEmit`.
- [x] **Android debug build** — triggered `assembleDebug` to validate gradle deps and TFLite native builds.

### ML Pipeline — Model Export (COMPLETE)
- [x] Resolved 3-way numpy dependency conflict (TF 2.13 / opencv / scipy)
  - `numpy==1.24.3`, `opencv-python==4.8.0.76`, `scipy==1.11.4`
  - `onnx==1.14.1`, `onnx2tf==1.17.5` installed `--no-deps`
  - `onnx-graphsurgeon`, `psutil`, `rich`, `h5py`, `onnxsim` added as onnx2tf missing deps
- [x] Fixed onnx2tf GitHub test-data download failure
  - Root cause: onnx2tf imported `download_test_image_data` by name — patching `utils.common_functions` didn't work
  - Fix: patch `onnx2tf.onnx2tf.download_test_image_data` (the correct runtime namespace)
- [x] Fixed partial SavedModel directory guard (check `saved_model.pb` not just dir existence)
- [x] Fixed Step 3 — onnx2tf already outputs TFLite directly; removed `TFLiteConverter.from_saved_model()` (fails on onnx2tf models — no serving signatures)
- [x] **`yunet.tflite` exported** — 147.9 KB, FP16, input `[1,640,640,3]`, 12 output tensors (3 scales × cls/obj/bbox/kps)
- [x] **`mobilefacenet_int8.tflite` exported** — 6.7 MB, FP16, input `[1,112,112,3]`, output `[1,512]` embedding
- [x] Models deployed to both platforms:
  - `FaceAuthApp/android/app/src/main/assets/yunet.tflite`
  - `FaceAuthApp/android/app/src/main/assets/mobilefacenet_int8.tflite`
  - `FaceAuthApp/ios/FaceAuthApp/yunet.tflite`
  - `FaceAuthApp/ios/FaceAuthApp/mobilefacenet_int8.tflite`
- [x] `.gitignore` updated — `.venv311/` now properly excluded
- [x] Commit `ec554c0`: `fix model export — onnx2tf patch + dep pins + tflite copy step`

---

## ✅ Done in Previous Sessions (Sessions 1–2)

- [x] RN 0.85.3 scaffold, dual Android/iOS target
- [x] ML pipeline scripts + pinned requirements.txt
- [x] Native TFLite modules (Kotlin + Swift + TS bridge)
- [x] All 4 screens (Home, Enroll, Verify, Sync) with OLED dark theme
- [x] Core services (EmbeddingDB, SyncQueue, AWSSync, livenessChecker)
- [x] Build config (gradle, Podfile, permissions, AndroidManifest)
- [x] Documentation suite (README, architecture, integration guide, benchmarks)
- [x] 12-slide animated HTML presentation

---

## 🔜 Next Steps

### High Priority
- [x] **MobileFaceNet L2 norm** — exported model output norm is ~1632 (not ~1.0 as expected)
  - Add L2 normalisation in the native code after inference, before cosine matching:
    `val norm = sqrt(emb.map { it*it }.sum()); val normalised = emb.map { it / norm }`
- [x] **Android debug build** — validates Gradle + TFLite dep resolution
  ```bash
  cd FaceAuthApp/android && ./gradlew assembleDebug
  ```
- [x] **TypeScript compiler check**
  ```bash
  cd FaceAuthApp && npx tsc --noEmit
  ```

### Medium Priority
- [ ] **iOS pod install** — `cd FaceAuthApp/ios && pod install` (Note: Requires macOS)
- [ ] **Xcode asset reference** — drag `.tflite` files into Xcode project tree (Copy items if needed)
- [ ] **Full device test** — install APK on Snapdragon 680, measure latency vs targets
- [x] **Jest tests** — write unit tests for `livenessChecker.ts` (Done, all tests pass + native modules mocked)

### Lower Priority (Post-Submission)
- [ ] Dedicated anti-spoof TFLite model (~2 MB, FAS dataset)
- [ ] AWS Cognito Identity Pool auth (replace static IAM keys)
- [ ] Indian demographic fine-tuning (ArcFace + CLAHE augmentation)
- [ ] Admin dashboard (DynamoDB → QuickSight)
- [x] React Native Reanimated for smoother liveness overlay (Done in Session 4)

---

## ⚠️ Known Issues / Watch Points

| Issue | Impact | Fix |
|---|---|---|
| MobileFaceNet norm ~1632 | Cosine matching broken | L2-normalise output in native code before matching |
| WatermelonDB + Hermes JSI | Potential crash | Ensure `jsi: true` in build config |
| iOS Metal delegate | No simulator support | Test on physical device only |
| Cosine threshold 0.65 | Tuning needed | Adjust after real-world testing |
| iOS camera permissions | App crash on iOS 17+ | Verify `NSCameraUsageDescription` in `Info.plist` |

---

## 📁 Key Files

| Purpose | Path |
|---|---|
| Entry point | `FaceAuthApp/App.tsx` |
| Navigation | `FaceAuthApp/src/navigation/AppNavigator.tsx` |
| Design system | `FaceAuthApp/src/theme.ts` |
| Android TFLite | `FaceAuthApp/android/.../FaceRecognitionModule.kt` |
| iOS TFLite | `FaceAuthApp/ios/FaceAuthApp/FaceRecognitionModule.swift` |
| JS bridge | `FaceAuthApp/src/native/FaceRecognitionModule.ts` |
| Liveness | `FaceAuthApp/src/utils/livenessChecker.ts` |
| Face DB | `FaceAuthApp/src/services/EmbeddingDB.ts` |
| Sync queue | `FaceAuthApp/src/services/SyncQueue.ts` |
| AWS upload | `FaceAuthApp/src/services/AWSSync.ts` |
| Presentation | `presentation/FaceAuth_Presentation.html` |
| Model export scripts | `ml_pipeline/model_export/` |
| YuNet TFLite (Android) | `FaceAuthApp/android/app/src/main/assets/yunet.tflite` |
| MobileFaceNet (Android) | `FaceAuthApp/android/app/src/main/assets/mobilefacenet_int8.tflite` |
| YuNet TFLite (iOS) | `FaceAuthApp/ios/FaceAuthApp/yunet.tflite` |
| MobileFaceNet (iOS) | `FaceAuthApp/ios/FaceAuthApp/mobilefacenet_int8.tflite` |
