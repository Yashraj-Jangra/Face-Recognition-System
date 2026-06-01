/**
 * FaceRecognitionModule.ts
 * ========================
 * JS/TS bridge to the native FaceRecognitionModule (Android Kotlin + iOS Swift).
 * Wraps the NativeModule with TypeScript types and convenience helpers.
 */

import { NativeModules, Platform } from 'react-native';

// ─── Types ────────────────────────────────────────────────────────────────────

export interface Landmark {
  x: number;
  y: number;
}

export interface FaceDetection {
  x: number;
  y: number;
  width: number;
  height: number;
  score: number;
  landmarks: Landmark[]; // 5 points: left-eye, right-eye, nose, left-mouth, right-mouth
}

export interface DetectionResult {
  faceDetected: boolean;
  faces: FaceDetection[];
}

export type Embedding = number[]; // 512-dimensional L2-normalised vector

// ─── Raw NativeModule ─────────────────────────────────────────────────────────

interface NativeFaceRecognitionModule {
  initialize(): Promise<boolean>;
  detectFace(base64Frame: string): Promise<DetectionResult>;
  getEmbedding(base64CroppedFace: string): Promise<Embedding>;
  release(): Promise<boolean>;
}

const { FaceRecognitionModule: Native } = NativeModules as {
  FaceRecognitionModule: NativeFaceRecognitionModule;
};

if (!Native) {
  console.warn(
    '[FaceRecognitionModule] Native module not found. ' +
    'Ensure the app is built with native code (not Expo Go). ' +
    'On Android, rebuild with `./gradlew assembleDebug`. ' +
    'On iOS, run `pod install` then rebuild.',
  );
}

// ─── Typed API ────────────────────────────────────────────────────────────────

let _initialized = false;

/**
 * Load TFLite models into memory. Call once at app startup.
 * Safe to call multiple times — returns immediately if already initialized.
 */
export async function initializeModels(): Promise<void> {
  if (_initialized) return;
  await Native.initialize();
  _initialized = true;
}

/**
 * Detect faces in a camera frame.
 * @param base64Jpeg - Base64-encoded JPEG of the full camera frame
 */
export async function detectFace(base64Jpeg: string): Promise<DetectionResult> {
  if (!_initialized) await initializeModels();
  return Native.detectFace(base64Jpeg);
}

/**
 * Extract a 512-dimensional face embedding from a cropped face image.
 * @param base64CroppedFace - Base64-encoded JPEG of the cropped face region
 */
export async function getEmbedding(base64CroppedFace: string): Promise<Embedding> {
  if (!_initialized) await initializeModels();
  return Native.getEmbedding(base64CroppedFace);
}

/**
 * Free native interpreter resources. Call when the feature is no longer needed.
 */
export async function releaseModels(): Promise<void> {
  if (!_initialized) return;
  await Native.release();
  _initialized = false;
}

/**
 * Platform-specific model loading info for debugging.
 */
export function getModuleInfo(): string {
  return `FaceAuth Native Module | Platform: ${Platform.OS} | Initialized: ${_initialized}`;
}
