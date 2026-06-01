/**
 * crypto.ts
 * =========
 * AES-256-GCM encryption of face embeddings using a device-derived key.
 *
 * On Android — key stored in Android Keystore (hardware-backed on API 23+)
 * On iOS     — key stored in iOS Secure Enclave / Keychain
 *
 * We use react-native-encrypted-storage as the Keychain/Keystore bridge,
 * combined with the Web Crypto API (available in Hermes via Expo polyfills)
 * for AES-GCM operations.
 *
 * Why encrypt embeddings?
 *   Even though raw face images are not stored, the 512-d embedding is a
 *   biometric identifier. Encrypting it at rest protects against extraction
 *   from SQLite files on rooted/jailbroken devices.
 */

import EncryptedStorage from 'react-native-encrypted-storage';
import QuickCrypto from 'react-native-quick-crypto';
import { Buffer } from 'buffer';

const KEY_ALIAS = 'com.datalake.faceauth.embedding_key';
const ALGORITHM = 'AES-GCM';
const KEY_LENGTH = 256;
const IV_LENGTH  = 12; // 96-bit IV recommended for GCM

// ─── Key management ──────────────────────────────────────────────────────────

/**
 * Retrieve or generate the AES-256 key for embedding encryption.
 * The raw key bytes are stored in EncryptedStorage (backed by Keystore/Keychain).
 */
async function getOrCreateKey(): Promise<any> {
  let rawKeyB64 = await EncryptedStorage.getItem(KEY_ALIAS);

  if (!rawKeyB64) {
    // Generate a new random 256-bit key
    const key = await QuickCrypto.subtle.generateKey(
      { name: ALGORITHM, length: KEY_LENGTH },
      true, // extractable so we can persist it
      ['encrypt', 'decrypt'],
    ) as any;
    const raw = await QuickCrypto.subtle.exportKey('raw', key) as ArrayBuffer;
    rawKeyB64 = Buffer.from(raw).toString('base64');
    await EncryptedStorage.setItem(KEY_ALIAS, rawKeyB64);
    return key;
  }

  const raw = Buffer.from(rawKeyB64, 'base64');
  return QuickCrypto.subtle.importKey(
    'raw',
    raw.buffer, // use ArrayBuffer instead of Buffer directly
    { name: ALGORITHM },
    false,
    ['encrypt', 'decrypt'],
  );
}

// ─── Encrypt ─────────────────────────────────────────────────────────────────

/**
 * Encrypt a Float32 embedding array.
 * Returns a Base64 string: <IV (12 bytes)> || <ciphertext>.
 */
export async function encryptEmbedding(embedding: number[]): Promise<string> {
  const key = await getOrCreateKey();
  const iv  = QuickCrypto.getRandomValues(new Uint8Array(IV_LENGTH));

  const plaintext = new Float32Array(embedding).buffer;
  const ciphertext = await QuickCrypto.subtle.encrypt(
    { name: ALGORITHM, iv },
    key,
    plaintext,
  );

  // Concatenate IV + ciphertext
  const combined = new Uint8Array(IV_LENGTH + ciphertext.byteLength);
  combined.set(iv, 0);
  combined.set(new Uint8Array(ciphertext), IV_LENGTH);

  return Buffer.from(combined).toString('base64');
}

// ─── Decrypt ─────────────────────────────────────────────────────────────────

/**
 * Decrypt a Base64-encoded encrypted embedding.
 * Returns the original Float32 number array.
 */
export async function decryptEmbedding(encryptedB64: string): Promise<number[]> {
  const key = await getOrCreateKey();
  const combined = Buffer.from(encryptedB64, 'base64');

  const iv         = combined.slice(0, IV_LENGTH);
  const ciphertext = combined.slice(IV_LENGTH);

  const plaintext = await QuickCrypto.subtle.decrypt(
    { name: ALGORITHM, iv },
    key,
    ciphertext,
  );

  const floats = new Float32Array(plaintext);
  return Array.from(floats);
}

/**
 * Wipe the encryption key. Use only when de-registering the device.
 * After calling this, all stored embeddings become unreadable.
 */
export async function purgeEncryptionKey(): Promise<void> {
  await EncryptedStorage.removeItem(KEY_ALIAS);
}
