/**
 * EmbeddingDB.ts
 * ==============
 * Local SQLite face embedding store with AES-256-GCM encryption.
 *
 * Schema:
 *   enrolled_faces (
 *     id           TEXT PRIMARY KEY,   -- UUID v4
 *     personnel_id TEXT NOT NULL,      -- e.g. "EMP-00123"
 *     display_name TEXT NOT NULL,
 *     embedding    TEXT NOT NULL,      -- AES-encrypted Base64
 *     created_at   TEXT NOT NULL,      -- ISO8601
 *     synced       INTEGER DEFAULT 0,  -- 0=pending, 1=synced
 *     photo_uri    TEXT               -- optional thumbnail (local path)
 *   )
 *
 * Usage:
 *   const db = EmbeddingDB.getInstance();
 *   await db.init();
 *   await db.enrollFace({ personnelId, displayName, embedding });
 *   const gallery = await db.getAllEmbeddings();
 */

import SQLite, { SQLiteDatabase } from 'react-native-sqlite-storage';
import { encryptEmbedding, decryptEmbedding } from '../utils/crypto';
import 'react-native-uuid';
import uuid from 'react-native-uuid';

SQLite.enablePromise(true);

export interface EnrolledFace {
  id: string;
  personnelId: string;
  displayName: string;
  embedding: number[];
  createdAt: string;
  synced: boolean;
  photoUri?: string;
}

export interface EmbeddingRecord {
  personnelId: string;
  displayName: string;
  embedding: number[];
}

const DB_NAME    = 'faceauth.db';
const TABLE_NAME = 'enrolled_faces';

export class EmbeddingDB {
  private static instance: EmbeddingDB;
  private db: SQLiteDatabase | null = null;

  static getInstance(): EmbeddingDB {
    if (!EmbeddingDB.instance) EmbeddingDB.instance = new EmbeddingDB();
    return EmbeddingDB.instance;
  }

  async init(): Promise<void> {
    if (this.db) return;
    this.db = await SQLite.openDatabase({ name: DB_NAME, location: 'default' });
    await this.db.executeSql(`
      CREATE TABLE IF NOT EXISTS ${TABLE_NAME} (
        id           TEXT PRIMARY KEY,
        personnel_id TEXT NOT NULL,
        display_name TEXT NOT NULL,
        embedding    TEXT NOT NULL,
        created_at   TEXT NOT NULL,
        synced       INTEGER DEFAULT 0,
        photo_uri    TEXT
      );
    `);
    await this.db.executeSql(
      `CREATE INDEX IF NOT EXISTS idx_personnel ON ${TABLE_NAME}(personnel_id);`,
    );
  }

  private assertInit(): SQLiteDatabase {
    if (!this.db) throw new Error('EmbeddingDB: call init() first');
    return this.db;
  }

  // ── Enroll ────────────────────────────────────────────────────────────────

  async enrollFace(record: EmbeddingRecord, photoUri?: string): Promise<string> {
    const db = this.assertInit();
    const id = uuid.v4() as string;
    const encryptedEmb = await encryptEmbedding(record.embedding);
    const now = new Date().toISOString();

    await db.executeSql(
      `INSERT INTO ${TABLE_NAME}
         (id, personnel_id, display_name, embedding, created_at, synced, photo_uri)
       VALUES (?, ?, ?, ?, ?, 0, ?);`,
      [id, record.personnelId, record.displayName, encryptedEmb, now, photoUri ?? null],
    );
    return id;
  }

  // ── Read ──────────────────────────────────────────────────────────────────

  /** Returns all enrolled faces with decrypted embeddings (for matching). */
  async getAllEmbeddings(): Promise<EnrolledFace[]> {
    const db = this.assertInit();
    const [res] = await db.executeSql(`SELECT * FROM ${TABLE_NAME};`);
    const faces: EnrolledFace[] = [];
    for (let i = 0; i < res.rows.length; i++) {
      const row = res.rows.item(i);
      const embedding = await decryptEmbedding(row.embedding);
      faces.push({
        id: row.id,
        personnelId: row.personnel_id,
        displayName: row.display_name,
        embedding,
        createdAt: row.created_at,
        synced: row.synced === 1,
        photoUri: row.photo_uri ?? undefined,
      });
    }
    return faces;
  }

  /** Return faces not yet synced to the server. */
  async getPendingSyncFaces(): Promise<EnrolledFace[]> {
    const db = this.assertInit();
    const [res] = await db.executeSql(
      `SELECT * FROM ${TABLE_NAME} WHERE synced = 0;`,
    );
    const faces: EnrolledFace[] = [];
    for (let i = 0; i < res.rows.length; i++) {
      const row = res.rows.item(i);
      const embedding = await decryptEmbedding(row.embedding);
      faces.push({
        id: row.id,
        personnelId: row.personnel_id,
        displayName: row.display_name,
        embedding,
        createdAt: row.created_at,
        synced: false,
        photoUri: row.photo_uri ?? undefined,
      });
    }
    return faces;
  }

  // ── Update ────────────────────────────────────────────────────────────────

  async markSynced(id: string): Promise<void> {
    const db = this.assertInit();
    await db.executeSql(
      `UPDATE ${TABLE_NAME} SET synced = 1 WHERE id = ?;`,
      [id],
    );
  }

  // ── Delete ────────────────────────────────────────────────────────────────

  async deleteFace(id: string): Promise<void> {
    const db = this.assertInit();
    await db.executeSql(`DELETE FROM ${TABLE_NAME} WHERE id = ?;`, [id]);
  }

  /** Purge all synced faces (call after successful server sync). */
  async purgeSyncedFaces(): Promise<number> {
    const db = this.assertInit();
    const [res] = await db.executeSql(
      `DELETE FROM ${TABLE_NAME} WHERE synced = 1;`,
    );
    return res.rowsAffected;
  }

  async getEnrolledCount(): Promise<number> {
    const db = this.assertInit();
    const [res] = await db.executeSql(
      `SELECT COUNT(*) as cnt FROM ${TABLE_NAME};`,
    );
    return res.rows.item(0).cnt as number;
  }
}
