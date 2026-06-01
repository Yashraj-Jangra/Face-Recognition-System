/**
 * SyncQueue.ts
 * ============
 * Offline-first attendance record queue powered by WatermelonDB.
 * Records accumulate locally when offline; sync fires when connectivity returns.
 *
 * Table: attendance_records
 *   id            — WatermelonDB auto ID
 *   personnel_id  — field personnel identifier
 *   verified_at   — ISO8601 timestamp of verification
 *   similarity    — cosine similarity score (float)
 *   liveness_score — 0-100 liveness composite
 *   challenge_type — blink | smile | turn_left | turn_right
 *   location_lat  — optional GPS latitude
 *   location_lng  — optional GPS longitude
 *   device_id     — device identifier
 *   synced        — boolean
 *   sync_retries  — retry count
 */

import { Database, Model, Q } from '@nozbe/watermelondb';
import { field, date, readonly } from '@nozbe/watermelondb/decorators';
import SQLiteAdapter from '@nozbe/watermelondb/adapters/sqlite';
import schema from './schema';

// ─── Model ───────────────────────────────────────────────────────────────────
export class AttendanceRecord extends Model {
  static table = 'attendance_records';

  @field('personnel_id')   personnelId!: string;
  @readonly @date('verified_at') verifiedAt!: Date;
  @field('similarity')     similarity!: number;
  @field('liveness_score') livenessScore!: number;
  @field('challenge_type') challengeType!: string;
  @field('location_lat')   locationLat!: number | null;
  @field('location_lng')   locationLng!: number | null;
  @field('device_id')      deviceId!: string;
  @field('synced')         synced!: boolean;
  @field('sync_retries')   syncRetries!: number;
}

// ─── Database singleton ───────────────────────────────────────────────────────
let _database: Database | null = null;

export function getDatabase(): Database {
  if (_database) return _database;
  const adapter = new SQLiteAdapter({
    schema,
    dbName: 'faceauth_sync',
    jsi: true,
    onSetUpError: (err) => console.error('WatermelonDB setup error:', err),
  });
  _database = new Database({
    adapter,
    modelClasses: [AttendanceRecord],
  });
  return _database;
}

// ─── Queue operations ─────────────────────────────────────────────────────────
export interface AttendancePayload {
  personnelId: string;
  similarity: number;
  livenessScore: number;
  challengeType: string;
  locationLat?: number;
  locationLng?: number;
  deviceId: string;
}

export async function enqueueAttendance(payload: AttendancePayload): Promise<void> {
  const db = getDatabase();
  await db.write(async () => {
    await db.get<AttendanceRecord>('attendance_records').create((record) => {
      record.personnelId   = payload.personnelId;
      record.similarity    = payload.similarity;
      record.livenessScore = payload.livenessScore;
      record.challengeType = payload.challengeType;
      record.locationLat   = payload.locationLat ?? null;
      record.locationLng   = payload.locationLng ?? null;
      record.deviceId      = payload.deviceId;
      record.synced        = false;
      record.syncRetries   = 0;
    });
  });
}

export async function getPendingRecords(): Promise<AttendanceRecord[]> {
  const db = getDatabase();
  return db
    .get<AttendanceRecord>('attendance_records')
    .query(Q.where('synced', false))
    .fetch();
}

export async function markRecordSynced(record: AttendanceRecord): Promise<void> {
  const db = getDatabase();
  await db.write(async () => {
    await record.update((r) => { r.synced = true; });
  });
}

export async function incrementRetry(record: AttendanceRecord): Promise<void> {
  const db = getDatabase();
  await db.write(async () => {
    await record.update((r) => { r.syncRetries = r.syncRetries + 1; });
  });
}

export async function deleteRecord(record: AttendanceRecord): Promise<void> {
  const db = getDatabase();
  await db.write(async () => {
    await record.destroyPermanently();
  });
}

export async function getTotalPendingCount(): Promise<number> {
  const db = getDatabase();
  return db
    .get<AttendanceRecord>('attendance_records')
    .query(Q.where('synced', false))
    .fetchCount();
}
