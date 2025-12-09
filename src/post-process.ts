/**
 * Post-processing - extract results from model outputs.
 *
 * Converts raw model logits/embeddings into structured extraction results.
 */

import type { Token } from './tokenizer.js';

export interface EntityResult {
  text: string;
  start: number;
  end: number;
  score: number;
}

export interface ClassificationResult {
  label: string;
  score: number;
}

export interface RelationResult {
  head: string;
  tail: string;
  score: number;
}

export interface SpanScore {
  start: number;
  end: number;
  score: number;
}

/**
 * Apply sigmoid activation to logits.
 */
export function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

/**
 * Apply softmax activation to an array of logits.
 */
export function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const expLogits = logits.map((x) => Math.exp(x - maxLogit));
  const sumExp = expLogits.reduce((a, b) => a + b, 0);
  return expLogits.map((x) => x / sumExp);
}

/**
 * Extract entity spans from model scores.
 */
export function extractEntitySpans(
  scores: number[],
  textTokens: Token[],
  originalText: string,
  maxWidth: number,
  threshold: number
): EntityResult[] {
  const results: EntityResult[] = [];
  const numTokens = textTokens.length;

  // Iterate over all possible spans
  for (let start = 0; start < numTokens; start++) {
    for (let width = 0; width < maxWidth && start + width < numTokens; width++) {
      const spanIdx = start * maxWidth + width;

      if (spanIdx >= scores.length) continue;

      const score = sigmoid(scores[spanIdx]);
      if (score >= threshold) {
        const endTokenIdx = start + width;
        const startChar = textTokens[start].start;
        const endChar = textTokens[endTokenIdx].end;

        results.push({
          text: originalText.slice(startChar, endChar),
          start: startChar,
          end: endChar,
          score,
        });
      }
    }
  }

  // Sort by score descending
  results.sort((a, b) => b.score - a.score);

  // Remove overlapping spans (keep highest scoring)
  return removeOverlappingSpans(results);
}

/**
 * Remove overlapping spans, keeping the highest scoring ones.
 */
function removeOverlappingSpans(spans: EntityResult[]): EntityResult[] {
  const filtered: EntityResult[] = [];

  for (const span of spans) {
    const overlaps = filtered.some(
      (existing) =>
        (span.start >= existing.start && span.start < existing.end) ||
        (span.end > existing.start && span.end <= existing.end) ||
        (span.start <= existing.start && span.end >= existing.end)
    );

    if (!overlaps) {
      filtered.push(span);
    }
  }

  return filtered;
}

/**
 * Extract classification results from scores.
 */
export function extractClassification(
  scores: number[],
  labels: string[],
  options: {
    multiLabel?: boolean;
    threshold?: number;
  } = {}
): ClassificationResult[] {
  const { multiLabel = false, threshold = 0.5 } = options;

  if (multiLabel) {
    // Multi-label: return all labels above threshold
    const results: ClassificationResult[] = [];
    for (let i = 0; i < labels.length; i++) {
      const score = sigmoid(scores[i]);
      if (score >= threshold) {
        results.push({ label: labels[i], score });
      }
    }
    return results.sort((a, b) => b.score - a.score);
  } else {
    // Single label: return best match using softmax
    const probs = softmax(scores);
    let maxIdx = 0;
    let maxProb = probs[0];
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > maxProb) {
        maxProb = probs[i];
        maxIdx = i;
      }
    }
    return [{ label: labels[maxIdx], score: maxProb }];
  }
}

/**
 * Group entity results by type.
 */
export function groupEntitiesByType(
  _entities: EntityResult[],
  entityTypes: string[],
  _scoresPerType: number[][]
): Record<string, EntityResult[]> {
  const result: Record<string, EntityResult[]> = {};

  for (const type of entityTypes) {
    result[type] = [];
  }

  // For now, return empty groups - full implementation requires proper embedding alignment
  return result;
}

/**
 * Format extraction results to match Python API output format.
 */
export function formatEntitiesOutput(
  grouped: Record<string, EntityResult[]>,
  dtype: 'str' | 'list' = 'list'
): Record<string, string | string[]> {
  const result: Record<string, string | string[]> = {};

  for (const [type, entities] of Object.entries(grouped)) {
    if (dtype === 'str') {
      result[type] = entities.length > 0 ? entities[0].text : '';
    } else {
      result[type] = entities.map((e) => e.text);
    }
  }

  return result;
}
