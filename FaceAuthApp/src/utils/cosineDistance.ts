/**
 * cosineDistance.ts
 * Pure JS / TypeScript embedding comparison utility.
 * No native dependencies — runs on JS thread for fast 512-d vector math.
 */

/** 512-dimensional face embedding vector */
export type Embedding = number[];

/**
 * Compute cosine similarity between two L2-normalised embeddings.
 * Returns a value in [0, 1] where 1 = identical faces.
 */
export function cosineSimilarity(a: Embedding, b: Embedding): number {
  if (a.length !== b.length) {
    throw new Error(`Embedding dimension mismatch: ${a.length} vs ${b.length}`);
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0) return 0;
  return dot / denom;
}

/**
 * Cosine distance = 1 - cosine similarity.
 * Lower = more similar. 0 = identical.
 */
export function cosineDistance(a: Embedding, b: Embedding): number {
  return 1 - cosineSimilarity(a, b);
}

/**
 * L2-normalise an embedding in-place.
 * MobileFaceNet outputs already normalised — call this defensively.
 */
export function l2Normalize(embedding: Embedding): Embedding {
  const norm = Math.sqrt(embedding.reduce((acc, v) => acc + v * v, 0));
  if (norm === 0) return embedding;
  return embedding.map(v => v / norm);
}

/**
 * Determine if two embeddings represent the same person.
 * @param a - Probe embedding (live camera)
 * @param b - Gallery embedding (enrolled)
 * @param threshold - Cosine similarity threshold (default 0.65).
 *   Tune upward (e.g. 0.70) for stricter security; downward for leniency.
 */
export function isSamePerson(
  a: Embedding,
  b: Embedding,
  threshold: number = 0.65,
): boolean {
  return cosineSimilarity(a, b) >= threshold;
}

/**
 * Find the best-matching enrolled face from a gallery.
 * Returns the matched entry and its similarity score, or null if no match.
 */
export function findBestMatch(
  probe: Embedding,
  gallery: Array<{ personnelId: string; embedding: Embedding }>,
  threshold: number = 0.65,
): { personnelId: string; similarity: number } | null {
  let bestId: string | null = null;
  let bestSim = -Infinity;

  for (const entry of gallery) {
    const sim = cosineSimilarity(probe, entry.embedding);
    if (sim > bestSim) {
      bestSim = sim;
      bestId = entry.personnelId;
    }
  }

  if (bestId !== null && bestSim >= threshold) {
    return { personnelId: bestId, similarity: bestSim };
  }
  return null;
}
