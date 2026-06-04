/**
 * HomeScreen.tsx — Dashboard with system status
 */
import React, { useEffect, useState, useCallback } from 'react';
import {
  View, Text, StyleSheet, ScrollView,
  TouchableOpacity, RefreshControl,
} from 'react-native';
import Animated, { useSharedValue, useAnimatedStyle, withRepeat, withTiming, withSequence } from 'react-native-reanimated';
import NetInfo from '@react-native-community/netinfo';
import { EmbeddingDB } from '../services/EmbeddingDB';
import { getTotalPendingCount } from '../services/SyncQueue';
import { startAutoSync, SyncResult } from '../services/AWSSync';
import { initializeModels } from '../native/FaceRecognitionModule';
import { colors, spacing, radius, typography } from '../theme';

interface StatusCard {
  label: string;
  value: string | number;
  accent?: string;
  sub?: string;
}

export default function HomeScreen({ navigation }: any) {
  const [isOnline, setIsOnline]         = useState(false);
  const [enrolledCount, setEnrolledCount] = useState(0);
  const [pendingSync, setPendingSync]   = useState(0);
  const [modelReady, setModelReady]     = useState(false);
  const [lastSync, setLastSync]         = useState<string>('Never');
  const [refreshing, setRefreshing]     = useState(false);
  const pulseAnim = useSharedValue(1);

  // Pulse animation for status dot
  useEffect(() => {
    pulseAnim.value = withRepeat(
      withSequence(
        withTiming(1.4, { duration: 800 }),
        withTiming(1.0, { duration: 800 })
      ),
      -1,
      false
    );
  }, [pulseAnim]);

  const animatedDotStyle = useAnimatedStyle(() => ({
    transform: [{ scale: pulseAnim.value }],
    backgroundColor: isOnline ? colors.success : colors.danger
  }));

  const loadStats = useCallback(async () => {
    const db = EmbeddingDB.getInstance();
    await db.init();
    setEnrolledCount(await db.getEnrolledCount());
    setPendingSync(await getTotalPendingCount());
  }, []);

  useEffect(() => {
    // Init models on app start
    initializeModels()
      .then(() => setModelReady(true))
      .catch(err => console.warn('Model init failed:', err));

    loadStats();

    // Monitor connectivity
    const unsub = NetInfo.addEventListener(state => {
      setIsOnline(!!state.isConnected);
    });

    // Auto-sync on reconnect
    const stopSync = startAutoSync((result: SyncResult) => {
      setLastSync(new Date().toLocaleTimeString());
      loadStats();
    });

    return () => { unsub(); stopSync(); };
  }, [loadStats]);

  const onRefresh = useCallback(async () => {
    setRefreshing(true);
    await loadStats();
    setRefreshing(false);
  }, [loadStats]);

  const cards: StatusCard[] = [
    {
      label: 'Enrolled Faces',
      value: enrolledCount,
      accent: colors.primary,
      sub: 'stored on-device',
    },
    {
      label: 'Pending Sync',
      value: pendingSync,
      accent: pendingSync > 0 ? colors.warning : colors.success,
      sub: pendingSync > 0 ? 'waiting for network' : 'all synced',
    },
    {
      label: 'AI Models',
      value: modelReady ? 'Ready' : 'Loading…',
      accent: modelReady ? colors.success : colors.warning,
      sub: 'YuNet + MobileFaceNet',
    },
    {
      label: 'Last Sync',
      value: lastSync,
      accent: colors.textSecondary,
      sub: 'UTC',
    },
  ];

  return (
    <ScrollView
      style={styles.root}
      contentContainerStyle={styles.content}
      refreshControl={
        <RefreshControl
          refreshing={refreshing}
          onRefresh={onRefresh}
          tintColor={colors.primary}
        />
      }
    >
      {/* Header */}
      <View style={styles.header}>
        <View>
          <Text style={styles.brand}>FaceAuth</Text>
          <Text style={styles.brandSub}>Offline Biometric System</Text>
        </View>
        <View style={styles.networkBadge}>
          <Animated.View style={[
            styles.statusDot,
            animatedDotStyle
          ]} />
          <Text style={styles.networkText}>
            {isOnline ? 'Online' : 'Offline'}
          </Text>
        </View>
      </View>

      {/* Offline banner */}
      {!isOnline && (
        <View style={styles.offlineBanner}>
          <Text style={styles.offlineIcon}>📵</Text>
          <Text style={styles.offlineText}>
            Working offline — attendance records queued locally
          </Text>
        </View>
      )}

      {/* Stats grid */}
      <View style={styles.grid}>
        {cards.map((card, i) => (
          <View key={i} style={styles.card}>
            <Text style={[styles.cardValue, { color: card.accent ?? colors.primary }]}>
              {card.value}
            </Text>
            <Text style={styles.cardLabel}>{card.label}</Text>
            {card.sub && <Text style={styles.cardSub}>{card.sub}</Text>}
          </View>
        ))}
      </View>

      {/* Quick actions */}
      <Text style={styles.sectionTitle}>Quick Actions</Text>
      <View style={styles.actions}>
        <ActionButton
          icon="◉"
          label="Verify Attendance"
          accent={colors.primary}
          onPress={() => navigation.navigate('Verify')}
        />
        <ActionButton
          icon="+"
          label="Enroll New Face"
          accent={colors.secondary}
          onPress={() => navigation.navigate('Enroll')}
        />
        <ActionButton
          icon="↑"
          label="Sync Records"
          accent={colors.success}
          onPress={() => navigation.navigate('Sync')}
          disabled={!isOnline}
        />
      </View>

      {/* Tech info */}
      <View style={styles.techBox}>
        <Text style={styles.techTitle}>System Stack</Text>
        {[
          ['Face Detection', 'YuNet ~370 KB (FP16)'],
          ['Recognition',    'MobileFaceNet INT8 ~1.9 MB'],
          ['Liveness',       'EAR Blink + Active Challenge'],
          ['Security',       'AES-256-GCM encrypted embeddings'],
          ['Sync',           'WatermelonDB → AWS DynamoDB/S3'],
        ].map(([k, v]) => (
          <View key={k} style={styles.techRow}>
            <Text style={styles.techKey}>{k}</Text>
            <Text style={styles.techVal}>{v}</Text>
          </View>
        ))}
      </View>
    </ScrollView>
  );
}

function ActionButton({
  icon, label, accent, onPress, disabled,
}: {
  icon: string; label: string; accent: string;
  onPress: () => void; disabled?: boolean;
}) {
  return (
    <TouchableOpacity
      style={[styles.actionBtn, { borderColor: accent, opacity: disabled ? 0.4 : 1 }]}
      onPress={onPress}
      disabled={disabled}
      activeOpacity={0.7}
    >
      <Text style={[styles.actionIcon, { color: accent }]}>{icon}</Text>
      <Text style={[styles.actionLabel, { color: accent }]}>{label}</Text>
    </TouchableOpacity>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.bg },
  content: { padding: spacing.lg, paddingBottom: spacing.xxl },
  header: {
    flexDirection: 'row', justifyContent: 'space-between',
    alignItems: 'flex-start', marginBottom: spacing.lg,
    paddingTop: spacing.xl,
  },
  brand: { ...typography.h1, letterSpacing: -0.5 },
  brandSub: { ...typography.caption, marginTop: 2 },
  networkBadge: {
    flexDirection: 'row', alignItems: 'center',
    backgroundColor: colors.bgCard,
    paddingHorizontal: spacing.md, paddingVertical: spacing.sm,
    borderRadius: radius.full, borderWidth: 1, borderColor: colors.border,
  },
  statusDot: { width: 8, height: 8, borderRadius: 4, marginRight: 6 },
  networkText: { ...typography.label },
  offlineBanner: {
    flexDirection: 'row', alignItems: 'center',
    backgroundColor: `${colors.warning}18`,
    borderWidth: 1, borderColor: `${colors.warning}44`,
    borderRadius: radius.md, padding: spacing.md,
    marginBottom: spacing.lg,
  },
  offlineIcon: { fontSize: 18, marginRight: spacing.sm },
  offlineText: { ...typography.body, color: colors.warning, flex: 1, fontSize: 13 },
  grid: {
    flexDirection: 'row', flexWrap: 'wrap',
    marginHorizontal: -spacing.sm / 2,
    marginBottom: spacing.lg,
  },
  card: {
    width: '50%', padding: spacing.sm / 2,
  },
  // inner card
  // Using nested styles would require extra View, simplified here:
  cardValue: { fontSize: 28, fontWeight: '700', marginTop: spacing.md },
  cardLabel: { ...typography.body, color: colors.textSecondary, fontSize: 13 },
  cardSub:   { ...typography.caption, marginTop: 2 },
  sectionTitle: { ...typography.h3, marginBottom: spacing.md },
  actions: { gap: spacing.sm, marginBottom: spacing.xl },
  actionBtn: {
    flexDirection: 'row', alignItems: 'center',
    backgroundColor: colors.bgCard,
    borderWidth: 1, borderRadius: radius.lg,
    padding: spacing.md,
  },
  actionIcon:  { fontSize: 20, marginRight: spacing.md },
  actionLabel: { ...typography.body, fontWeight: '600', fontSize: 15 },
  techBox: {
    backgroundColor: colors.bgCard,
    borderRadius: radius.lg, padding: spacing.md,
    borderWidth: 1, borderColor: colors.border,
  },
  techTitle: { ...typography.label, marginBottom: spacing.sm, color: colors.primary },
  techRow: {
    flexDirection: 'row', justifyContent: 'space-between',
    paddingVertical: spacing.xs,
    borderBottomWidth: 1, borderBottomColor: colors.border,
  },
  techKey: { ...typography.label },
  techVal: { ...typography.caption, color: colors.primary, textAlign: 'right', flex: 1, marginLeft: spacing.sm },
});
