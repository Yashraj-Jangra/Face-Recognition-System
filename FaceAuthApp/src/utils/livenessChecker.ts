/**
 * livenessChecker.ts
 * ==================
 * Offline liveness detection using facial landmark geometry.
 *
 * Two complementary strategies:
 *  1. PASSIVE  — EAR (Eye Aspect Ratio) blink detection across frames.
 *  2. ACTIVE   — Random challenge (blink / smile / turn-left / turn-right)
 *                verified against landmark deltas.
 *
 * Landmark convention: 468-point MediaPipe Face Mesh
 * (or a compatible 5-pt subset from YuNet for basic checks).
 */

export type Point2D = { x: number; y: number; z?: number };

export type FaceLandmarks = Point2D[]; // 468 points (MediaPipe) or 5 points (YuNet)

// ─── MediaPipe Face Mesh landmark indices ────────────────────────────────────
// Eyes
const LEFT_EYE  = [33, 160, 158, 133, 153, 144]; // P1-P6 for EAR
const RIGHT_EYE = [263, 387, 385, 362, 380, 373];
// Mouth corners for smile detection
const MOUTH_LEFT  = 61;
const MOUTH_RIGHT = 291;
const MOUTH_TOP   = 13;
const MOUTH_BOTTOM = 14;
// Nose tip for head-pose
const NOSE_TIP = 1;
// Cheeks for head-turn estimation
const LEFT_CHEEK  = 234;
const RIGHT_CHEEK = 454;

// ─── Challenge Types ─────────────────────────────────────────────────────────
export type LivenessChallenge = 'blink' | 'smile' | 'turn_left' | 'turn_right';

export const CHALLENGE_LABELS: Record<LivenessChallenge, string> = {
  blink:      'Please blink your eyes',
  smile:      'Please smile',
  turn_left:  'Turn your head slowly to the left',
  turn_right: 'Turn your head slowly to the right',
};

/** Pick a random challenge */
export function randomChallenge(): LivenessChallenge {
  const challenges: LivenessChallenge[] = ['blink', 'smile', 'turn_left', 'turn_right'];
  return challenges[Math.floor(Math.random() * challenges.length)];
}

// ─── Eye Aspect Ratio (EAR) ──────────────────────────────────────────────────
function euclidean(a: Point2D, b: Point2D): number {
  return Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);
}

/**
 * EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
 * Threshold: < 0.21 indicates closed eye.
 */
function computeEAR(pts: Point2D[], indices: number[]): number {
  const [i1, i2, i3, i4, i5, i6] = indices;
  if (!pts[i1] || !pts[i6]) return 1.0; // guard for 5-pt landmarks
  const A = euclidean(pts[i2], pts[i6]);
  const B = euclidean(pts[i3], pts[i5]);
  const C = euclidean(pts[i1], pts[i4]);
  return (A + B) / (2.0 * C);
}

export function averageEAR(landmarks: FaceLandmarks): number {
  if (landmarks.length < 6) return 1.0; // 5-pt or fewer — fallback
  const leftEAR  = computeEAR(landmarks, LEFT_EYE);
  const rightEAR = computeEAR(landmarks, RIGHT_EYE);
  return (leftEAR + rightEAR) / 2.0;
}

// ─── Blink Detector ──────────────────────────────────────────────────────────
const EAR_THRESHOLD = 0.21; // below = eye closed
const BLINK_CONSECUTIVE_FRAMES = 2; // min frames of closure

export class BlinkDetector {
  private closedCount = 0;
  private blinkCount  = 0;
  private wasOpen     = true;

  update(landmarks: FaceLandmarks): boolean {
    const ear = averageEAR(landmarks);
    const isClosed = ear < EAR_THRESHOLD;

    if (isClosed) {
      this.closedCount++;
    } else {
      if (!this.wasOpen && this.closedCount >= BLINK_CONSECUTIVE_FRAMES) {
        this.blinkCount++;
      }
      this.closedCount = 0;
    }
    this.wasOpen = !isClosed;
    return this.blinkCount > 0;
  }

  getBlinkCount() { return this.blinkCount; }
  reset() { this.closedCount = 0; this.blinkCount = 0; this.wasOpen = true; }
}

// ─── Smile Detector ──────────────────────────────────────────────────────────
const SMILE_RATIO_THRESHOLD = 0.38; // mouth width / face height

export function detectSmile(landmarks: FaceLandmarks): boolean {
  if (landmarks.length < 468) return false;
  const mw = euclidean(landmarks[MOUTH_LEFT], landmarks[MOUTH_RIGHT]);
  const mh = euclidean(landmarks[MOUTH_TOP], landmarks[MOUTH_BOTTOM]);
  const leftCheek  = landmarks[LEFT_CHEEK];
  const rightCheek = landmarks[RIGHT_CHEEK];
  const faceWidth  = euclidean(leftCheek, rightCheek);
  const ratio = faceWidth > 0 ? mw / faceWidth : 0;
  return ratio > SMILE_RATIO_THRESHOLD && mh > 5; // mouth open + wide
}

// ─── Head-Pose / Turn Detector ───────────────────────────────────────────────
/** Returns horizontal offset of nose tip relative to face midline (-1 .. +1) */
export function headTurnOffset(landmarks: FaceLandmarks): number {
  if (landmarks.length < 468) return 0;
  const lc = landmarks[LEFT_CHEEK];
  const rc = landmarks[RIGHT_CHEEK];
  const nt = landmarks[NOSE_TIP];
  const midX = (lc.x + rc.x) / 2;
  const faceWidth = Math.abs(rc.x - lc.x);
  if (faceWidth === 0) return 0;
  return (nt.x - midX) / faceWidth; // negative = turned left, positive = right
}

const HEAD_TURN_THRESHOLD = 0.18; // ~15-20° turn

export function detectTurnLeft(landmarks: FaceLandmarks): boolean {
  return headTurnOffset(landmarks) < -HEAD_TURN_THRESHOLD;
}

export function detectTurnRight(landmarks: FaceLandmarks): boolean {
  return headTurnOffset(landmarks) > HEAD_TURN_THRESHOLD;
}

// ─── Texture Anti-Spoof (LBP proxy) ──────────────────────────────────────────
/**
 * Lightweight texture variance check on the face crop pixel array.
 * A printed photo or screen replay has lower local variance than a live face.
 * This is a heuristic — not a trained anti-spoof model.
 * Real-world deployment should supplement with a dedicated anti-spoof TFLite model.
 *
 * @param pixelData - RGBA Uint8Array of the face crop (64×64 recommended)
 * @returns true if texture variance suggests a live face
 */
export function passesTextureCheck(pixelData: Uint8Array, width = 64, height = 64): boolean {
  // Convert to greyscale, compute block variance
  const grey: number[] = [];
  for (let i = 0; i < width * height; i++) {
    const r = pixelData[i * 4];
    const g = pixelData[i * 4 + 1];
    const b = pixelData[i * 4 + 2];
    grey.push(0.299 * r + 0.587 * g + 0.114 * b);
  }
  const mean = grey.reduce((a, b) => a + b, 0) / grey.length;
  const variance = grey.reduce((a, v) => a + (v - mean) ** 2, 0) / grey.length;
  // Live faces typically have variance > 200 in controlled lab light;
  // printed photos can dip below 120 due to ink dot patterns.
  return variance > 150;
}

// ─── Master Liveness Checker ─────────────────────────────────────────────────
export interface LivenessResult {
  passed: boolean;
  challenge: LivenessChallenge;
  passiveBlinkDetected: boolean;
  challengeCompleted: boolean;
  textureOK: boolean;
  score: number; // 0-100 composite
}

export class LivenessChecker {
  private blinkDetector = new BlinkDetector();
  readonly challenge: LivenessChallenge;
  private challengeCompleted = false;
  private textureOK = false;
  private frameCount = 0;

  constructor(challenge: LivenessChallenge = randomChallenge()) {
    this.challenge = challenge;
  }

  /**
   * Feed one frame's landmarks + face crop to the checker.
   * Call this on every camera frame (~15-30 fps).
   */
  processFrame(
    landmarks: FaceLandmarks,
    faceCrop: Uint8Array | null = null,
    cropWidth = 64,
    cropHeight = 64,
  ): LivenessResult {
    this.frameCount++;

    // Passive blink (always running)
    const blinkDetected = this.blinkDetector.update(landmarks);

    // Texture check (run on first available crop)
    if (faceCrop && !this.textureOK) {
      this.textureOK = passesTextureCheck(faceCrop, cropWidth, cropHeight);
    }

    // Active challenge verification
    if (!this.challengeCompleted) {
      switch (this.challenge) {
        case 'blink':
          this.challengeCompleted = this.blinkDetector.getBlinkCount() >= 1;
          break;
        case 'smile':
          this.challengeCompleted = detectSmile(landmarks);
          break;
        case 'turn_left':
          this.challengeCompleted = detectTurnLeft(landmarks);
          break;
        case 'turn_right':
          this.challengeCompleted = detectTurnRight(landmarks);
          break;
      }
    }

    // Composite score
    let score = 0;
    if (blinkDetected)            score += 30;
    if (this.challengeCompleted)  score += 50;
    if (this.textureOK)           score += 20;

    const passed = this.challengeCompleted && (blinkDetected || this.textureOK);

    return {
      passed,
      challenge: this.challenge,
      passiveBlinkDetected: blinkDetected,
      challengeCompleted: this.challengeCompleted,
      textureOK: this.textureOK,
      score,
    };
  }

  reset() {
    this.blinkDetector.reset();
    this.challengeCompleted = false;
    this.textureOK = false;
    this.frameCount = 0;
  }
}
