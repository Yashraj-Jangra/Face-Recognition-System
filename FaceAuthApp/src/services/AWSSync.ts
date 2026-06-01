/**
 * AWSSync.ts
 * ==========
 * Syncs pending offline attendance records and face enrollments to AWS.
 *
 * Architecture:
 *   - Attendance records → DynamoDB table `faceauth-attendance`
 *   - Face embeddings (encrypted blobs) → S3 bucket `datalake-faceauth-embeddings`
 *   - On confirmed ACK → local record marked synced + purged
 *
 * Configuration via environment variables (set in .env via react-native-config):
 *   AWS_REGION, AWS_BUCKET_NAME, AWS_DYNAMO_TABLE,
 *   AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
 *
 * In production, replace static credentials with:
 *   - AWS Cognito Identity Pool (federated identity, no credentials on device)
 *   - Or presigned S3 URLs fetched from your app server
 */

import NetInfo from '@react-native-community/netinfo';
import { S3Client, PutObjectCommand } from '@aws-sdk/client-s3';
import { DynamoDBClient, PutItemCommand } from '@aws-sdk/client-dynamodb';
import {
  getPendingRecords,
  markRecordSynced,
  incrementRetry,
  AttendanceRecord,
} from './SyncQueue';
import { EmbeddingDB } from './EmbeddingDB';

// ─── AWS Clients ──────────────────────────────────────────────────────────────
const REGION     = process.env.AWS_REGION     ?? 'ap-south-1';
const BUCKET     = process.env.AWS_BUCKET_NAME ?? 'datalake-faceauth-embeddings';
const DYNAMO_TBL = process.env.AWS_DYNAMO_TABLE ?? 'faceauth-attendance';

function makeS3(): S3Client {
  return new S3Client({
    region: REGION,
    credentials: {
      accessKeyId:     process.env.AWS_ACCESS_KEY_ID     ?? '',
      secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY ?? '',
    },
  });
}

function makeDynamo(): DynamoDBClient {
  return new DynamoDBClient({
    region: REGION,
    credentials: {
      accessKeyId:     process.env.AWS_ACCESS_KEY_ID     ?? '',
      secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY ?? '',
    },
  });
}

// ─── Backoff helper ───────────────────────────────────────────────────────────
function backoffMs(retries: number): number {
  return Math.min(1000 * 2 ** retries, 60_000); // max 60s
}

// ─── Sync single attendance record ────────────────────────────────────────────
async function syncAttendanceRecord(
  record: AttendanceRecord,
  dynamo: DynamoDBClient,
): Promise<boolean> {
  try {
    await dynamo.send(
      new PutItemCommand({
        TableName: DYNAMO_TBL,
        Item: {
          id:            { S: record.id },
          personnel_id:  { S: record.personnelId },
          verified_at:   { S: new Date(record.verifiedAt).toISOString() },
          similarity:    { N: String(record.similarity) },
          liveness_score:{ N: String(record.livenessScore) },
          challenge_type:{ S: record.challengeType },
          location_lat:  { N: String(record.locationLat ?? 0) },
          location_lng:  { N: String(record.locationLng ?? 0) },
          device_id:     { S: record.deviceId },
        },
        ConditionExpression: 'attribute_not_exists(id)', // idempotent
      }),
    );
    await markRecordSynced(record);
    return true;
  } catch (err: any) {
    if (err?.name === 'ConditionalCheckFailedException') {
      // Already exists on server — treat as success
      await markRecordSynced(record);
      return true;
    }
    console.warn(`[AWSSync] Failed to sync record ${record.id}:`, err?.message);
    await incrementRetry(record);
    return false;
  }
}

// ─── Sync pending face enrollments ────────────────────────────────────────────
async function syncEnrollments(s3: S3Client): Promise<void> {
  const db = EmbeddingDB.getInstance();
  const pending = await db.getPendingSyncFaces();

  for (const face of pending) {
    try {
      const key = `enrollments/${face.personnelId}/${face.id}.json`;
      const body = JSON.stringify({
        id:          face.id,
        personnelId: face.personnelId,
        displayName: face.displayName,
        // Note: embedding is NOT sent to cloud — only metadata.
        // Embedding stays on-device for privacy compliance.
        createdAt:   face.createdAt,
        deviceId:    face.photoUri ?? 'unknown',
      });
      await s3.send(
        new PutObjectCommand({
          Bucket:      BUCKET,
          Key:         key,
          Body:        body,
          ContentType: 'application/json',
        }),
      );
      await db.markSynced(face.id);
    } catch (err) {
      console.warn(`[AWSSync] Failed to sync enrollment ${face.id}:`, err);
    }
  }
}

// ─── Main sync orchestrator ───────────────────────────────────────────────────
export interface SyncResult {
  attendanceSynced:  number;
  attendanceFailed:  number;
  enrollmentsSynced: number;
  purgedLocal:       number;
}

export async function runSync(): Promise<SyncResult> {
  const net = await NetInfo.fetch();
  if (!net.isConnected) {
    throw new Error('No network connectivity. Sync deferred.');
  }

  const s3     = makeS3();
  const dynamo = makeDynamo();

  let attendanceSynced  = 0;
  let attendanceFailed  = 0;

  // Sync attendance records
  const pending = await getPendingRecords();
  for (const record of pending) {
    // Respect exponential backoff based on retry count
    if (record.syncRetries > 0) {
      const delay = backoffMs(record.syncRetries);
      await new Promise<void>(r => setTimeout(r, Math.min(delay, 5000)));
    }
    const ok = await syncAttendanceRecord(record, dynamo);
    if (ok) attendanceSynced++;
    else     attendanceFailed++;
  }

  // Sync new enrollments (metadata only)
  await syncEnrollments(s3);
  const db = EmbeddingDB.getInstance();
  const enrollmentsSynced = (await db.getAllEmbeddings()).filter(f => f.synced).length;

  // Purge synced local data
  const purgedLocal = await db.purgeSyncedFaces();

  return {
    attendanceSynced,
    attendanceFailed,
    enrollmentsSynced,
    purgedLocal,
  };
}

/**
 * Subscribe to network changes and auto-trigger sync when connectivity returns.
 * Call once at app startup.
 */
export function startAutoSync(onSync?: (result: SyncResult) => void): () => void {
  const unsubscribe = NetInfo.addEventListener(async (state) => {
    if (state.isConnected && state.isInternetReachable) {
      try {
        const result = await runSync();
        console.info('[AWSSync] Auto-sync complete:', result);
        onSync?.(result);
      } catch (err) {
        console.warn('[AWSSync] Auto-sync failed:', err);
      }
    }
  });
  return unsubscribe; // call to stop listening
}
