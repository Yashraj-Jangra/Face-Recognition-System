/**
 * VerifyScreen.tsx
 * ================
 * Live attendance verification with dual liveness detection:
 *  - PASSIVE: EAR blink detection (auto, no prompt)
 *  - ACTIVE: Random challenge (blink / smile / turn-left / turn-right)
 *
 * Flow:
 *  1. Load enrolled gallery from SQLite
 *  2. Start camera + real-time face detection
 *  3. Run liveness checks across frames
 *  4. On pass → run recognition → match against gallery
 *  5. Log result to offline queue
 */
import React, { useRef, useState, useCallback, useEffect } from 'react';
import {
  View, Text, StyleSheet, TouchableOpacity,
  ActivityIndicator, Vibration,
} from 'react-native';
import Animated, { useSharedValue, useAnimatedStyle, withRepeat, withSequence, withTiming } from 'react-native-reanimated';
import { Camera, useCameraPermission, useCameraDevice } from 'react-native-vision-camera';
import { detectFace, getEmbedding } from '../native/FaceRecognitionModule';
import { EmbeddingDB, EnrolledFace } from '../services/EmbeddingDB';
import {
  LivenessChecker, randomChallenge, CHALLENGE_LABELS, LivenessResult,
} from '../utils/livenessChecker';
import { findBestMatch } from '../utils/cosineDistance';
import { enqueueAttendance } from '../services/SyncQueue';
import { colors, spacing, radius, typography } from '../theme';
import NetInfo from '@react-native-community/netinfo';

type VerifyState = 'idle' | 'liveness' | 'recognizing' | 'success' | 'failed' | 'spoof';

const FRAME_INTERVAL_MS = 100; // ~10 fps for JS-side processing

export default function VerifyScreen() {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('front');

  const [state, setState]               = useState<VerifyState>('idle');
  const [gallery, setGallery]           = useState<EnrolledFace[]>([]);
  const [challenge, setChallenge]       = useState(randomChallenge());
  const [livenessResult, setLivenessResult] = useState<LivenessResult | null>(null);
  const [matchedName, setMatchedName]   = useState('');
  const [similarity, setSimilarity]     = useState(0);
  const [elapsedMs, setElapsedMs]       = useState(0);

  const cameraRef       = useRef<any>(null);
  const checkerRef      = useRef(new LivenessChecker(challenge));
  const processingRef   = useRef(false);
  const startTimeRef    = useRef(0);
  const timerRef        = useRef<ReturnType<typeof setInterval> | null>(null);

  // Ring pulse animation
  const ringAnim = useSharedValue(1);

  useEffect(() => {
    if (state === 'liveness') {
      ringAnim.value = withRepeat(
        withSequence(
          withTiming(1.08, { duration: 600 }),
          withTiming(1.0, { duration: 600 })
        ),
        -1, // infinite
        false
      );
    } else {
      ringAnim.value = 1; // reset
    }
  }, [state, ringAnim]);

  const ringAnimatedStyle = useAnimatedStyle(() => ({
    transform: [{ scale: ringAnim.value }]
  }));

  useEffect(() => {
    const loadGallery = async () => {
      const db = EmbeddingDB.getInstance();
      await db.init();
      setGallery(await db.getAllEmbeddings());
    };
    loadGallery();
    if (!hasPermission) requestPermission();
  }, [hasPermission, requestPermission]);

  const startVerification = useCallback(async () => {
    const newChallenge = randomChallenge();
    setChallenge(newChallenge);
    checkerRef.current = new LivenessChecker(newChallenge);
    setState('liveness');
    setLivenessResult(null);
    setMatchedName('');
    startTimeRef.current = Date.now();

    // Start elapsed timer
    timerRef.current = setInterval(() => {
      setElapsedMs(Date.now() - startTimeRef.current);
    }, 100);

    // Start frame polling
    pollFrames();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gallery]);

  const stopTimer = () => {
    if (timerRef.current) { clearInterval(timerRef.current); timerRef.current = null; }
  };

  const pollFrames = useCallback(async () => {
    if (!cameraRef.current || state === 'recognizing') return;

    const poll = async () => {
      if (processingRef.current) return;
      processingRef.current = true;
      try {
        const photo   = await cameraRef.current!.takePhoto({ qualityPrioritization: 'speed' });
        const base64  = await fileToBase64(photo.path);
        const result  = await detectFace(base64);

        if (!result.faceDetected) {
          processingRef.current = false;
          return;
        }

        // Map face detection landmarks to MediaPipe-compatible format (5-pt → liveness)
        const landmarks = result.faces[0].landmarks.map(l => ({ x: l.x, y: l.y }));
        const lResult   = checkerRef.current.processFrame(landmarks as any, null);
        setLivenessResult(lResult);

        if (lResult.passed) {
          stopTimer();
          // Run recognition
          setState('recognizing');
          const emb   = await getEmbedding(base64);
          const match = findBestMatch(emb, gallery.map(f => ({ personnelId: f.personnelId, embedding: f.embedding })));

          const elapsed = Date.now() - startTimeRef.current;
          setElapsedMs(elapsed);

          if (match) {
            const person = gallery.find(f => f.personnelId === match.personnelId);
            setMatchedName(person?.displayName ?? match.personnelId);
            setSimilarity(match.similarity);
            setState('success');
            Vibration.vibrate(200);

            // Enqueue attendance record
            await enqueueAttendance({
              personnelId:   match.personnelId,
              similarity:    match.similarity,
              livenessScore: lResult.score,
              challengeType: lResult.challenge,
              deviceId:      'device-001', // replace with DeviceInfo.getUniqueId()
            });
          } else {
            setState('failed');
            Vibration.vibrate([100, 100, 100]);
          }
          processingRef.current = false;
          return;
        }

        processingRef.current = false;
        // Schedule next frame
        setTimeout(poll, FRAME_INTERVAL_MS);
      } catch {
        processingRef.current = false;
      }
    };

    poll();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gallery, state]);

  const reset = () => {
    stopTimer();
    setState('idle');
    setLivenessResult(null);
    setMatchedName('');
    setSimilarity(0);
    setElapsedMs(0);
    processingRef.current = false;
  };

  if (!device) {
    return (
      <View style={styles.root}>
        <Text style={styles.errorText}>Front camera unavailable</Text>
      </View>
    );
  }

  return (
    <View style={styles.root}>
      {/* Camera always mounted for snappy response */}
      <Camera
        ref={cameraRef}
        style={styles.cameraLayer}
        device={device}
        isActive={state === 'liveness' || state === 'recognizing'}
      />

      {/* Overlay UI */}
      <View style={styles.overlay}>

        {/* State: Idle */}
        {state === 'idle' && (
          <View style={styles.centered}>
            <Text style={styles.idleIcon}>◉</Text>
            <Text style={styles.idleTitle}>Attendance Verification</Text>
            <Text style={styles.idleSub}>
              {gallery.length} face{gallery.length !== 1 ? 's' : ''} enrolled
            </Text>
            <TouchableOpacity
              style={[styles.primaryBtn, gallery.length === 0 && { opacity: 0.4 }]}
              onPress={startVerification}
              disabled={gallery.length === 0}
            >
              <Text style={styles.primaryBtnText}>
                {gallery.length === 0 ? 'No faces enrolled yet' : 'Start Verification'}
              </Text>
            </TouchableOpacity>
          </View>
        )}

        {/* State: Liveness */}
        {state === 'liveness' && (
          <>
            {/* Face guide ring */}
            <Animated.View style={[
              styles.faceRing,
              ringAnimatedStyle,
              {
                borderColor: livenessResult?.challengeCompleted
                  ? colors.success
                  : colors.primary,
              },
            ]} />

            {/* Challenge prompt */}
            <View style={styles.challengeBox}>
              <Text style={styles.challengeEmoji}>
                {challenge === 'blink' ? '👁' : challenge === 'smile' ? '😊' :
                  challenge === 'turn_left' ? '◀' : '▶'}
              </Text>
              <Text style={styles.challengeText}>
                {CHALLENGE_LABELS[challenge]}
              </Text>
            </View>

            {/* Liveness progress */}
            {livenessResult && (
              <View style={styles.livenessProgress}>
                <ProgressPill label="Blink" done={livenessResult.passiveBlinkDetected} />
                <ProgressPill label="Challenge" done={livenessResult.challengeCompleted} />
                <ProgressPill label="Texture" done={livenessResult.textureOK} />
                <View style={styles.scoreBox}>
                  <Text style={styles.scoreText}>{livenessResult.score}%</Text>
                  <Text style={styles.scoreLabel}>liveness</Text>
                </View>
              </View>
            )}

            {/* Elapsed */}
            <Text style={styles.elapsed}>{(elapsedMs / 1000).toFixed(1)}s</Text>

            <TouchableOpacity style={styles.cancelBtn} onPress={reset}>
              <Text style={styles.cancelText}>Cancel</Text>
            </TouchableOpacity>
          </>
        )}

        {/* State: Recognizing */}
        {state === 'recognizing' && (
          <View style={styles.centered}>
            <ActivityIndicator size="large" color={colors.primary} />
            <Text style={styles.recognizingText}>Recognizing face…</Text>
          </View>
        )}

        {/* State: Success */}
        {state === 'success' && (
          <View style={styles.resultCard}>
            <Text style={styles.resultIcon}>✅</Text>
            <Text style={styles.resultTitle}>Verified!</Text>
            <Text style={styles.resultName}>{matchedName}</Text>
            <View style={styles.resultMeta}>
              <MetaRow label="Match score" value={`${(similarity * 100).toFixed(1)}%`} />
              <MetaRow label="Time"        value={`${elapsedMs}ms`} />
              <MetaRow label="Challenge"   value={challenge.replace('_', ' ')} />
              <MetaRow label="Saved"       value="Offline queue ✓" />
            </View>
            <TouchableOpacity style={styles.primaryBtn} onPress={reset}>
              <Text style={styles.primaryBtnText}>Next →</Text>
            </TouchableOpacity>
          </View>
        )}

        {/* State: Failed */}
        {state === 'failed' && (
          <View style={styles.resultCard}>
            <Text style={styles.resultIcon}>❌</Text>
            <Text style={[styles.resultTitle, { color: colors.danger }]}>No Match</Text>
            <Text style={styles.resultSub}>Face not recognized in enrolled database</Text>
            <TouchableOpacity style={[styles.primaryBtn, { backgroundColor: colors.danger }]} onPress={reset}>
              <Text style={styles.primaryBtnText}>Try Again</Text>
            </TouchableOpacity>
          </View>
        )}

      </View>
    </View>
  );
}

function ProgressPill({ label, done }: { label: string; done: boolean }) {
  return (
    <View style={[styles.pill, done && styles.pillDone]}>
      <Text style={[styles.pillText, done && styles.pillTextDone]}>
        {done ? '✓' : '…'} {label}
      </Text>
    </View>
  );
}

function MetaRow({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.metaRow}>
      <Text style={styles.metaLabel}>{label}</Text>
      <Text style={styles.metaValue}>{value}</Text>
    </View>
  );
}

async function fileToBase64(filePath: string): Promise<string> {
  const cleanPath = filePath.startsWith('file://') ? filePath : `file://${filePath}`;
  const response  = await fetch(cleanPath);
  const blob      = await response.blob();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve((reader.result as string).split(',')[1]);
    reader.onerror   = reject;
    reader.readAsDataURL(blob);
  });
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#000' },
  cameraLayer: { ...StyleSheet.absoluteFill },
  overlay: {
    ...StyleSheet.absoluteFill,
    alignItems: 'center', justifyContent: 'center',
  },
  processingOverlay: {
    ...StyleSheet.absoluteFill,
    backgroundColor: `${colors.bg}CC`,
    alignItems: 'center', justifyContent: 'center',
  },
  centered: { alignItems: 'center', padding: spacing.xl },
  idleIcon: { fontSize: 72, marginBottom: spacing.md },
  idleTitle: { ...typography.h2, color: '#fff', marginBottom: spacing.sm, textAlign: 'center' },
  idleSub:   { ...typography.body, color: colors.textSecondary, marginBottom: spacing.xl },
  primaryBtn: {
    backgroundColor: colors.primary, borderRadius: radius.lg,
    paddingVertical: spacing.md, paddingHorizontal: spacing.xl,
  },
  primaryBtnText: { color: colors.bg, fontWeight: '700', fontSize: 16 },
  // Liveness
  faceRing: {
    width: 240, height: 300, borderRadius: 120,
    borderWidth: 3, borderColor: colors.primary, borderStyle: 'dashed',
  },
  challengeBox: {
    position: 'absolute', bottom: 180,
    backgroundColor: colors.overlay, borderRadius: radius.lg,
    paddingHorizontal: spacing.lg, paddingVertical: spacing.md,
    alignItems: 'center',
  },
  challengeEmoji: { fontSize: 36, marginBottom: spacing.xs },
  challengeText:  { color: '#fff', fontSize: 16, fontWeight: '600', textAlign: 'center' },
  livenessProgress: {
    position: 'absolute', top: 80,
    flexDirection: 'row', alignItems: 'center', gap: spacing.sm,
  },
  pill: {
    backgroundColor: colors.bgCard, borderRadius: radius.full,
    paddingHorizontal: spacing.sm, paddingVertical: spacing.xs,
    borderWidth: 1, borderColor: colors.border,
  },
  pillDone: { backgroundColor: `${colors.success}22`, borderColor: colors.success },
  pillText:     { color: colors.textMuted, fontSize: 11 },
  pillTextDone: { color: colors.success },
  scoreBox: { alignItems: 'center' },
  scoreText:  { color: colors.primary, fontWeight: '700', fontSize: 18 },
  scoreLabel: { color: colors.textMuted, fontSize: 10 },
  elapsed: { position: 'absolute', top: 48, right: spacing.lg, color: colors.textMuted, fontSize: 12 },
  cancelBtn: { position: 'absolute', bottom: 50 },
  cancelText: { color: colors.textMuted, fontSize: 14 },
  recognizingText: { color: '#fff', fontSize: 16, marginTop: spacing.md },
  // Result
  resultCard: {
    width: '85%', backgroundColor: colors.bgCard,
    borderRadius: radius.xl, padding: spacing.xl,
    alignItems: 'center', borderWidth: 1, borderColor: colors.border,
  },
  resultIcon:  { fontSize: 56, marginBottom: spacing.sm },
  resultTitle: { ...typography.h2, color: colors.success, marginBottom: spacing.xs },
  resultName:  { ...typography.h3, marginBottom: spacing.lg },
  resultSub:   { ...typography.body, textAlign: 'center', marginBottom: spacing.lg },
  resultMeta:  { width: '100%', marginBottom: spacing.lg },
  metaRow: {
    flexDirection: 'row', justifyContent: 'space-between',
    paddingVertical: spacing.sm, borderBottomWidth: 1, borderBottomColor: colors.border,
  },
  metaLabel: { ...typography.label },
  metaValue: { ...typography.body, color: colors.primary },
  errorText: { color: colors.danger, textAlign: 'center', flex: 1, textAlignVertical: 'center', fontSize: 16 },
});
