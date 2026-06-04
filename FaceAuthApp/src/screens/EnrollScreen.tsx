/**
 * EnrollScreen.tsx
 * ================
 * Field enrollment flow:
 *  1. Camera preview with face detection overlay
 *  2. Personnel ID input
 *  3. Capture face → run embedding → encrypt → store in SQLite
 */
import React, { useRef, useState, useCallback, useEffect } from 'react';
import {
  View, Text, StyleSheet, TouchableOpacity,
  TextInput, Alert, ActivityIndicator,
} from 'react-native';
import Animated, { useSharedValue, useAnimatedStyle, withRepeat, withTiming, Easing } from 'react-native-reanimated';
import { Camera, useCameraPermission, useCameraDevice } from 'react-native-vision-camera';
import { detectFace, getEmbedding } from '../native/FaceRecognitionModule';
import { EmbeddingDB } from '../services/EmbeddingDB';
import { colors, spacing, radius, typography } from '../theme';

type Step = 'form' | 'camera' | 'processing' | 'done';

export default function EnrollScreen() {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('front');

  const [step, setStep]               = useState<Step>('form');
  const [personnelId, setPersonnelId] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [statusMsg, setStatusMsg]     = useState('');
  const [faceBox, setFaceBox]         = useState<null | { x: number; y: number; w: number; h: number }>(null);
  const [capturedId, setCapturedId]   = useState('');

  const cameraRef = useRef<any>(null);
  const scanAnim = useSharedValue(0);

  // Scanning line animation
  useEffect(() => {
    if (step !== 'camera') return;
    scanAnim.value = withRepeat(
      withTiming(1, {
        duration: 2000,
        easing: Easing.inOut(Easing.ease),
      }),
      -1, // infinite
      false
    );
    return () => { scanAnim.value = 0; };
  }, [step, scanAnim]);

  const scanAnimatedStyle = useAnimatedStyle(() => {
    // Interpolate 0 -> 1 to 0 -> 260
    return {
      transform: [{ translateY: scanAnim.value * 260 }]
    };
  });

  const startCamera = useCallback(async () => {
    if (!hasPermission) {
      const granted = await requestPermission();
      if (!granted) {
        Alert.alert('Camera required', 'Please grant camera permission to enroll.');
        return;
      }
    }
    if (!personnelId.trim() || !displayName.trim()) {
      Alert.alert('Missing fields', 'Enter Personnel ID and Name before proceeding.');
      return;
    }
    setStep('camera');
    setStatusMsg('Position face in frame and press Capture');
  }, [hasPermission, requestPermission, personnelId, displayName]);

  const captureAndEnroll = useCallback(async () => {
    if (!cameraRef.current) return;
    setStep('processing');
    setStatusMsg('Capturing…');

    try {
      // Take photo
      const photo = await cameraRef.current.takePhoto({ qualityPrioritization: 'quality' });

      setStatusMsg('Detecting face…');
      // Read as base64 (react-native-fs or fetch trick)
      const base64 = await fileToBase64(photo.path);
      const result = await detectFace(base64);

      if (!result.faceDetected || result.faces.length === 0) {
        Alert.alert('No face detected', 'Make sure your face is clearly visible and try again.');
        setStep('camera');
        return;
      }

      const face = result.faces[0];
      setFaceBox({ x: face.x, y: face.y, w: face.width, h: face.height });

      setStatusMsg('Extracting embedding…');
      // Crop face region and get embedding
      const croppedBase64 = await cropFaceBase64(base64, face);
      const embedding = await getEmbedding(croppedBase64);

      setStatusMsg('Saving securely…');
      const db = EmbeddingDB.getInstance();
      await db.init();
      const id = await db.enrollFace({ personnelId, displayName, embedding });
      setCapturedId(id);

      setStep('done');
      setStatusMsg(`Enrolled successfully! ID: ${personnelId}`);
    } catch (err: any) {
      Alert.alert('Enrollment failed', err?.message ?? 'Unknown error');
      setStep('camera');
    }
  }, [personnelId, displayName]);

  const reset = () => {
    setStep('form');
    setPersonnelId('');
    setDisplayName('');
    setFaceBox(null);
    setCapturedId('');
    setStatusMsg('');
  };

  if (step === 'form') {
    return (
      <View style={styles.root}>
        <Text style={styles.title}>Enroll New Personnel</Text>
        <Text style={styles.sub}>Register a face for offline authentication</Text>

        <View style={styles.form}>
          <Text style={styles.inputLabel}>Personnel ID *</Text>
          <TextInput
            style={styles.input}
            value={personnelId}
            onChangeText={setPersonnelId}
            placeholder="e.g. EMP-00123"
            placeholderTextColor={colors.textMuted}
            autoCapitalize="characters"
          />

          <Text style={styles.inputLabel}>Full Name *</Text>
          <TextInput
            style={styles.input}
            value={displayName}
            onChangeText={setDisplayName}
            placeholder="e.g. Rajesh Kumar"
            placeholderTextColor={colors.textMuted}
          />

          <TouchableOpacity style={styles.primaryBtn} onPress={startCamera}>
            <Text style={styles.primaryBtnText}>Open Camera →</Text>
          </TouchableOpacity>
        </View>

        <View style={styles.infoBox}>
          <Text style={styles.infoTitle}>🔒 Privacy Notice</Text>
          <Text style={styles.infoText}>
            Only a 512-dimensional mathematical embedding is stored — no photos are saved.
            The embedding is encrypted with AES-256-GCM using a device-bound key.
          </Text>
        </View>
      </View>
    );
  }

  if (step === 'camera' || step === 'processing') {
    if (!device) {
      return (
        <View style={styles.root}>
          <Text style={styles.errorText}>Front camera not available</Text>
        </View>
      );
    }

    // Removed scanY interpolation, moved to useAnimatedStyle

    return (
      <View style={styles.cameraRoot}>
        <Camera
          ref={cameraRef}
          style={StyleSheet.absoluteFill}
          device={device}
          isActive={step === 'camera'}
        />

        {/* Face guide oval */}
        <View style={styles.overlay}>
          <View style={styles.guideOval} />
          {/* Scanning line */}
          <Animated.View style={[styles.scanLine, scanAnimatedStyle]} />
        </View>

        {/* HUD */}
        <View style={styles.hud}>
          <Text style={styles.hudPersonnel}>📋 {personnelId} — {displayName}</Text>
          <Text style={styles.hudStatus}>{statusMsg}</Text>
        </View>

        {step === 'camera' ? (
          <TouchableOpacity style={styles.captureBtn} onPress={captureAndEnroll}>
            <View style={styles.captureBtnInner} />
          </TouchableOpacity>
        ) : (
          <View style={styles.processingBanner}>
            <ActivityIndicator color={colors.primary} size="large" />
            <Text style={styles.processingText}>{statusMsg}</Text>
          </View>
        )}
      </View>
    );
  }

  // Done
  return (
    <View style={styles.root}>
      <View style={styles.successIcon}>
        <Text style={{ fontSize: 64 }}>✅</Text>
      </View>
      <Text style={styles.title}>Enrolled!</Text>
      <Text style={styles.sub}>{statusMsg}</Text>
      <View style={styles.summaryBox}>
        <SummaryRow label="Personnel ID"  value={personnelId} />
        <SummaryRow label="Name"          value={displayName} />
        <SummaryRow label="Record ID"     value={capturedId.slice(0, 8) + '…'} />
        <SummaryRow label="Status"        value="Pending sync" />
      </View>
      <TouchableOpacity style={styles.primaryBtn} onPress={reset}>
        <Text style={styles.primaryBtnText}>Enroll Another</Text>
      </TouchableOpacity>
    </View>
  );
}

function SummaryRow({ label, value }: { label: string; value: string }) {
  return (
    <View style={styles.summaryRow}>
      <Text style={styles.summaryLabel}>{label}</Text>
      <Text style={styles.summaryValue}>{value}</Text>
    </View>
  );
}

// ── Helpers ──────────────────────────────────────────────────────────────────

async function fileToBase64(filePath: string): Promise<string> {
  // On RN: use fetch on file:// URI to get blob, then convert
  const cleanPath = filePath.startsWith('file://') ? filePath : `file://${filePath}`;
  const response  = await fetch(cleanPath);
  const blob      = await response.blob();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = (reader.result as string).split(',')[1];
      resolve(result);
    };
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

async function cropFaceBase64(
  fullBase64: string,
  face: { x: number; y: number; width: number; height: number },
): Promise<string> {
  // In production: use react-native-image-crop-picker or canvas-based crop.
  // For prototype: return full frame (MobileFaceNet handles scale variation well).
  return fullBase64;
}

const styles = StyleSheet.create({
  root: {
    flex: 1, backgroundColor: colors.bg,
    padding: spacing.lg, paddingTop: spacing.xxl,
  },
  title: { ...typography.h1, marginBottom: spacing.sm },
  sub: { ...typography.body, marginBottom: spacing.xl },
  form: { gap: spacing.md, marginBottom: spacing.xl },
  inputLabel: { ...typography.label, marginBottom: spacing.xs },
  input: {
    backgroundColor: colors.bgCard, borderWidth: 1, borderColor: colors.border,
    borderRadius: radius.md, padding: spacing.md,
    color: colors.textPrimary, fontSize: 15,
  },
  primaryBtn: {
    backgroundColor: colors.primary, borderRadius: radius.lg,
    padding: spacing.md, alignItems: 'center', marginTop: spacing.sm,
  },
  primaryBtnText: { color: colors.bg, fontWeight: '700', fontSize: 16 },
  infoBox: {
    backgroundColor: colors.bgCard, borderRadius: radius.md,
    padding: spacing.md, borderWidth: 1, borderColor: colors.border,
  },
  infoTitle: { ...typography.label, color: colors.primary, marginBottom: spacing.xs },
  infoText: { ...typography.caption, lineHeight: 18 },
  // Camera
  cameraRoot: { flex: 1, backgroundColor: '#000' },
  overlay: {
    ...StyleSheet.absoluteFill,
    alignItems: 'center', justifyContent: 'center',
  },
  guideOval: {
    width: 220, height: 280,
    borderRadius: 110,
    borderWidth: 2, borderColor: colors.primary,
    borderStyle: 'dashed',
  },
  scanLine: {
    position: 'absolute', width: 220, height: 2,
    backgroundColor: `${colors.primary}88`,
  },
  hud: {
    position: 'absolute', top: 60, left: 0, right: 0,
    alignItems: 'center',
  },
  hudPersonnel: {
    color: colors.textPrimary, fontWeight: '600', fontSize: 14,
    backgroundColor: colors.overlay, paddingHorizontal: 12, paddingVertical: 4,
    borderRadius: radius.full, overflow: 'hidden',
  },
  hudStatus: {
    color: colors.primary, fontSize: 13, marginTop: 6,
  },
  captureBtn: {
    position: 'absolute', bottom: 60, alignSelf: 'center',
    width: 72, height: 72, borderRadius: 36,
    backgroundColor: 'transparent',
    borderWidth: 4, borderColor: colors.primary,
    alignItems: 'center', justifyContent: 'center',
  },
  captureBtnInner: {
    width: 54, height: 54, borderRadius: 27,
    backgroundColor: colors.primary,
  },
  processingBanner: {
    position: 'absolute', bottom: 60, alignSelf: 'center',
    alignItems: 'center', gap: spacing.sm,
  },
  processingText: { color: colors.primary, fontSize: 14 },
  // Done
  successIcon: { alignItems: 'center', marginBottom: spacing.lg, marginTop: spacing.xxl },
  summaryBox: {
    backgroundColor: colors.bgCard, borderRadius: radius.lg,
    padding: spacing.md, marginBottom: spacing.lg,
    borderWidth: 1, borderColor: colors.border,
  },
  summaryRow: {
    flexDirection: 'row', justifyContent: 'space-between',
    paddingVertical: spacing.sm, borderBottomWidth: 1, borderBottomColor: colors.border,
  },
  summaryLabel: { ...typography.label },
  summaryValue: { ...typography.body, color: colors.primary },
  errorText: { ...typography.body, color: colors.danger, textAlign: 'center', flex: 1, textAlignVertical: 'center' },
});
