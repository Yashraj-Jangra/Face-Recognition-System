/**
 * SyncScreen.tsx
 * ==============
 * View and manage the offline sync queue.
 * Shows pending attendance records + enrolled faces pending upload.
 * Manual sync trigger + auto-sync status.
 */
import React, { useState, useCallback, useEffect } from 'react';
import {
  View, Text, StyleSheet, ScrollView,
  TouchableOpacity, RefreshControl, ActivityIndicator, Alert,
} from 'react-native';
import NetInfo from '@react-native-community/netinfo';
import { getPendingRecords, getTotalPendingCount, AttendanceRecord } from '../services/SyncQueue';
import { EmbeddingDB, EnrolledFace } from '../services/EmbeddingDB';
import { runSync, SyncResult } from '../services/AWSSync';
import { colors, spacing, radius, typography } from '../theme';

export default function SyncScreen() {
  const [isOnline, setIsOnline]               = useState(false);
  const [syncing, setSyncing]                 = useState(false);
  const [pendingRecords, setPendingRecords]   = useState<AttendanceRecord[]>([]);
  const [pendingFaces, setPendingFaces]       = useState<EnrolledFace[]>([]);
  const [totalPending, setTotalPending]       = useState(0);
  const [lastResult, setLastResult]           = useState<SyncResult | null>(null);
  const [refreshing, setRefreshing]           = useState(false);

  const loadData = useCallback(async () => {
    const records  = await getPendingRecords();
    const db       = EmbeddingDB.getInstance();
    await db.init();
    const faces    = await db.getPendingSyncFaces();
    const total    = await getTotalPendingCount();
    setPendingRecords(records);
    setPendingFaces(faces);
    setTotalPending(total);
  }, []);

  useEffect(() => {
    loadData();
    const unsub = NetInfo.addEventListener(s => setIsOnline(!!s.isConnected));
    return unsub;
  }, [loadData]);

  const onRefresh = useCallback(async () => {
    setRefreshing(true);
    await loadData();
    setRefreshing(false);
  }, [loadData]);

  const handleSync = useCallback(async () => {
    if (!isOnline) {
      Alert.alert('No connection', 'Connect to a network to sync records.');
      return;
    }
    setSyncing(true);
    try {
      const result = await runSync();
      setLastResult(result);
      await loadData();
      Alert.alert(
        'Sync Complete',
        `Attendance: ${result.attendanceSynced} synced, ${result.attendanceFailed} failed.\n` +
        `Enrollments: ${result.enrollmentsSynced} synced.\n` +
        `Purged: ${result.purgedLocal} local records.`,
      );
    } catch (err: any) {
      Alert.alert('Sync failed', err?.message ?? 'Unknown error');
    } finally {
      setSyncing(false);
    }
  }, [isOnline, loadData]);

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
      <Text style={styles.title}>Sync Manager</Text>
      <Text style={styles.sub}>Offline-first queue → AWS DynamoDB + S3</Text>

      {/* Network status */}
      <View style={[styles.networkCard, { borderColor: isOnline ? colors.success : colors.danger }]}>
        <View style={[styles.netDot, { backgroundColor: isOnline ? colors.success : colors.danger }]} />
        <View style={{ flex: 1 }}>
          <Text style={styles.netStatus}>{isOnline ? 'Connected' : 'Offline'}</Text>
          <Text style={styles.netSub}>
            {isOnline ? 'Sync available' : 'Records queued locally — will sync on reconnect'}
          </Text>
        </View>
      </View>

      {/* Summary counters */}
      <View style={styles.counterRow}>
        <CounterCard
          value={totalPending}
          label="Attendance"
          sub="pending"
          color={totalPending > 0 ? colors.warning : colors.success}
        />
        <CounterCard
          value={pendingFaces.length}
          label="Enrollments"
          sub="pending"
          color={pendingFaces.length > 0 ? colors.warning : colors.success}
        />
        <CounterCard
          value={lastResult?.purgedLocal ?? 0}
          label="Purged"
          sub="last run"
          color={colors.textMuted}
        />
      </View>

      {/* Sync button */}
      <TouchableOpacity
        style={[
          styles.syncBtn,
          !isOnline && styles.syncBtnDisabled,
        ]}
        onPress={handleSync}
        disabled={!isOnline || syncing}
      >
        {syncing ? (
          <ActivityIndicator color={colors.bg} />
        ) : (
          <Text style={styles.syncBtnText}>
            {isOnline ? '↑  Sync Now' : '📵  Waiting for Network'}
          </Text>
        )}
      </TouchableOpacity>

      {/* Last sync result */}
      {lastResult && (
        <View style={styles.resultCard}>
          <Text style={styles.resultTitle}>Last Sync Result</Text>
          <ResultRow label="Attendance synced" value={lastResult.attendanceSynced} />
          <ResultRow label="Attendance failed" value={lastResult.attendanceFailed} color={lastResult.attendanceFailed > 0 ? colors.danger : undefined} />
          <ResultRow label="Enrollments synced" value={lastResult.enrollmentsSynced} />
          <ResultRow label="Records purged" value={lastResult.purgedLocal} />
        </View>
      )}

      {/* Pending attendance records */}
      {pendingRecords.length > 0 && (
        <>
          <Text style={styles.sectionTitle}>Pending Attendance ({pendingRecords.length})</Text>
          {pendingRecords.map((r, i) => (
            <View key={r.id} style={styles.recordCard}>
              <View style={styles.recordHeader}>
                <Text style={styles.recordId}>{r.personnelId}</Text>
                <View style={styles.retryBadge}>
                  <Text style={styles.retryText}>
                    {r.syncRetries > 0 ? `retry ${r.syncRetries}` : 'queued'}
                  </Text>
                </View>
              </View>
              <Text style={styles.recordTime}>
                {new Date(r.verifiedAt).toLocaleString()}
              </Text>
              <Text style={styles.recordMeta}>
                match {(r.similarity * 100).toFixed(1)}% · liveness {r.livenessScore}% · {r.challengeType.replace('_', ' ')}
              </Text>
            </View>
          ))}
        </>
      )}

      {/* Pending enrollments */}
      {pendingFaces.length > 0 && (
        <>
          <Text style={styles.sectionTitle}>Pending Enrollments ({pendingFaces.length})</Text>
          {pendingFaces.map(f => (
            <View key={f.id} style={styles.recordCard}>
              <Text style={styles.recordId}>{f.displayName}</Text>
              <Text style={styles.recordMeta}>ID: {f.personnelId}</Text>
              <Text style={styles.recordTime}>{new Date(f.createdAt).toLocaleString()}</Text>
            </View>
          ))}
        </>
      )}

      {/* Empty state */}
      {totalPending === 0 && pendingFaces.length === 0 && (
        <View style={styles.emptyState}>
          <Text style={{ fontSize: 48 }}>✓</Text>
          <Text style={styles.emptyText}>Everything synced</Text>
        </View>
      )}

      {/* Architecture note */}
      <View style={styles.archBox}>
        <Text style={styles.archTitle}>Sync Architecture</Text>
        <Text style={styles.archText}>
          {'• Attendance records → AWS DynamoDB (ap-south-1)\n'}
          {'• Face metadata only → AWS S3 (embeddings stay on-device)\n'}
          {'• Exponential backoff: 1s → 2s → 4s → … → 60s max\n'}
          {'• Idempotent PutItem — safe to retry on timeout\n'}
          {'• On ACK: local synced records are purged'}
        </Text>
      </View>
    </ScrollView>
  );
}

function CounterCard({ value, label, sub, color }: {
  value: number; label: string; sub: string; color: string;
}) {
  return (
    <View style={styles.counterCard}>
      <Text style={[styles.counterValue, { color }]}>{value}</Text>
      <Text style={styles.counterLabel}>{label}</Text>
      <Text style={styles.counterSub}>{sub}</Text>
    </View>
  );
}

function ResultRow({ label, value, color }: { label: string; value: number; color?: string }) {
  return (
    <View style={styles.resultRow}>
      <Text style={styles.resultLabel}>{label}</Text>
      <Text style={[styles.resultValue, color ? { color } : {}]}>{value}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.bg },
  content: { padding: spacing.lg, paddingTop: spacing.xxl, paddingBottom: spacing.xxl },
  title: { ...typography.h1 },
  sub:   { ...typography.body, marginBottom: spacing.lg },
  networkCard: {
    flexDirection: 'row', alignItems: 'center',
    backgroundColor: colors.bgCard, borderRadius: radius.lg,
    padding: spacing.md, borderWidth: 1, marginBottom: spacing.md, gap: spacing.md,
  },
  netDot: { width: 12, height: 12, borderRadius: 6 },
  netStatus: { ...typography.h3, fontSize: 16 },
  netSub: { ...typography.caption, marginTop: 2 },
  counterRow: { flexDirection: 'row', gap: spacing.sm, marginBottom: spacing.lg },
  counterCard: {
    flex: 1, backgroundColor: colors.bgCard, borderRadius: radius.md,
    padding: spacing.md, alignItems: 'center',
    borderWidth: 1, borderColor: colors.border,
  },
  counterValue: { fontSize: 28, fontWeight: '700' },
  counterLabel: { ...typography.label, marginTop: 2 },
  counterSub:   { ...typography.caption },
  syncBtn: {
    backgroundColor: colors.primary, borderRadius: radius.lg,
    padding: spacing.md, alignItems: 'center', marginBottom: spacing.lg,
  },
  syncBtnDisabled: { backgroundColor: colors.bgElevated },
  syncBtnText: { color: colors.bg, fontWeight: '700', fontSize: 16 },
  resultCard: {
    backgroundColor: colors.bgCard, borderRadius: radius.lg,
    padding: spacing.md, marginBottom: spacing.lg,
    borderWidth: 1, borderColor: colors.border,
  },
  resultTitle: { ...typography.label, color: colors.primary, marginBottom: spacing.sm },
  resultRow: {
    flexDirection: 'row', justifyContent: 'space-between',
    paddingVertical: spacing.xs,
  },
  resultLabel: { ...typography.label },
  resultValue: { ...typography.body, color: colors.success },
  sectionTitle: { ...typography.h3, marginBottom: spacing.sm, marginTop: spacing.md },
  recordCard: {
    backgroundColor: colors.bgCard, borderRadius: radius.md,
    padding: spacing.md, marginBottom: spacing.sm,
    borderWidth: 1, borderColor: colors.border,
  },
  recordHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  recordId: { ...typography.h3, fontSize: 15 },
  retryBadge: {
    backgroundColor: `${colors.warning}22`, borderRadius: radius.full,
    paddingHorizontal: spacing.sm, paddingVertical: 2,
  },
  retryText: { color: colors.warning, fontSize: 11 },
  recordTime: { ...typography.caption, marginTop: 4 },
  recordMeta: { ...typography.caption, color: colors.primary, marginTop: 2 },
  emptyState: { alignItems: 'center', paddingVertical: spacing.xxl },
  emptyText:  { ...typography.h3, color: colors.textMuted, marginTop: spacing.md },
  archBox: {
    backgroundColor: colors.bgCard, borderRadius: radius.lg,
    padding: spacing.md, marginTop: spacing.lg,
    borderWidth: 1, borderColor: colors.border,
  },
  archTitle: { ...typography.label, color: colors.primary, marginBottom: spacing.sm },
  archText:  { ...typography.caption, lineHeight: 20 },
});
