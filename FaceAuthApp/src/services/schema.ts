/**
 * schema.ts — WatermelonDB schema for FaceAuth
 */
import { appSchema, tableSchema } from '@nozbe/watermelondb';

export default appSchema({
  version: 1,
  tables: [
    tableSchema({
      name: 'attendance_records',
      columns: [
        { name: 'personnel_id',   type: 'string' },
        { name: 'verified_at',    type: 'number' },
        { name: 'similarity',     type: 'number' },
        { name: 'liveness_score', type: 'number' },
        { name: 'challenge_type', type: 'string' },
        { name: 'location_lat',   type: 'number', isOptional: true },
        { name: 'location_lng',   type: 'number', isOptional: true },
        { name: 'device_id',      type: 'string' },
        { name: 'synced',         type: 'boolean' },
        { name: 'sync_retries',   type: 'number' },
      ],
    }),
  ],
});
