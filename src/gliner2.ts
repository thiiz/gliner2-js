/**
 * GLiNER2 - Main API class for information extraction.
 *
 * Provides the same interface as the Python GLiNER2 library.
 */

import * as path from 'node:path';
import * as fs from 'node:fs';
import { ModelRunner } from './inference.js';
import { Schema, createSchema, type FieldDType } from './schema.js';
import { preprocessForInference } from './schema-transformer.js';
import { tokenize } from './tokenizer.js';
import { extractClassification, type EntityResult } from './post-process.js';

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

export interface ExtractEntitiesResult {
  entities: Record<string, string[]>;
}

export interface ClassifyTextResult {
  [task: string]: string | string[];
}

export interface ExtractJsonResult {
  [structure: string]: Array<Record<string, string | string[]>>;
}

export interface ExtractRelationsResult {
  relation_extraction: Record<string, Array<[string, string]>>;
}

export interface ExtractResult {
  entities?: Record<string, string[]>;
  relation_extraction?: Record<string, Array<[string, string]>>;
  [key: string]: unknown;
}

export interface GLiNER2Options {
  threshold?: number;
}

interface ModelConfigFile {
  model_name: string;
  max_width: number;
  hidden_size: number;
  vocab_size: number;
  special_tokens: {
    pad_token: string;
    unk_token: string;
    cls_token: string;
    sep_token: string;
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper functions
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Compute cosine similarity between two vectors.
 */
function cosineSimilarity(a: Float32Array, b: Float32Array, offset1: number, offset2: number, dim: number): number {
  let dotProduct = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < dim; i++) {
    const valA = a[offset1 + i];
    const valB = b[offset2 + i];
    dotProduct += valA * valB;
    normA += valA * valA;
    normB += valB * valB;
  }

  const denominator = Math.sqrt(normA) * Math.sqrt(normB);
  if (denominator === 0) return 0;
  return dotProduct / denominator;
}

/**
 * Get embedding vector from a flat array at a specific token position.
 */
function getEmbedding(embeddings: Float32Array, tokenIdx: number, hiddenSize: number): Float32Array {
  const start = tokenIdx * hiddenSize;
  return embeddings.slice(start, start + hiddenSize);
}

// ─────────────────────────────────────────────────────────────────────────────
// GLiNER2 Class
// ─────────────────────────────────────────────────────────────────────────────

/**
 * GLiNER2 - Advanced information extraction model.
 *
 * @example
 * ```typescript
 * const extractor = await GLiNER2.fromPretrained('./models/gliner2');
 *
 * const result = await extractor.extractEntities(
 *   'Apple CEO Tim Cook announced iPhone 15 in Cupertino.',
 *   ['company', 'person', 'product', 'location']
 * );
 * // { entities: { company: ['Apple'], person: ['Tim Cook'], ... } }
 * ```
 */
export class GLiNER2 {
  private modelRunner: ModelRunner;
  private maxWidth = 8;
  private hiddenSize = 768;

  private constructor() {
    this.modelRunner = new ModelRunner({ maxWidth: this.maxWidth });
  }

  /**
   * Load a pre-trained GLiNER2 model from a directory.
   *
   * The directory should contain:
   * - model.onnx: The ONNX model file
   * - tokenizer.json: The tokenizer configuration
   * - config.json: Model configuration (optional)
   */
  static async fromPretrained(modelPath: string): Promise<GLiNER2> {
    const instance = new GLiNER2();

    const modelFile = path.join(modelPath, 'model.onnx');
    const tokenizerDir = modelPath;

    // Load config if available
    const configFile = path.join(modelPath, 'config.json');
    if (fs.existsSync(configFile)) {
      const config: ModelConfigFile = JSON.parse(fs.readFileSync(configFile, 'utf-8'));
      instance.maxWidth = config.max_width;
      instance.hiddenSize = config.hidden_size;
      instance.modelRunner.setConfig({
        maxWidth: config.max_width,
        hiddenSize: config.hidden_size,
      });
    }

    await instance.modelRunner.load(modelFile);
    await instance.modelRunner.loadTokenizer(tokenizerDir);

    return instance;
  }

  /**
   * Create a new schema for defining extraction tasks.
   */
  createSchema(): Schema {
    return createSchema();
  }

  /**
   * Extract named entities from text.
   *
   * @param text - Input text to process
   * @param entityTypes - Entity types to extract (list or dict with descriptions)
   * @param options - Extraction options
   */
  async extractEntities(
    text: string,
    entityTypes: string[] | Record<string, string>,
    options: GLiNER2Options = {}
  ): Promise<ExtractEntitiesResult> {
    const { threshold = 0.3 } = options;

    // Normalize entity types
    const entityTypesList = Array.isArray(entityTypes)
      ? entityTypes
      : Object.keys(entityTypes);

    // Build schema
    const schema = this.createSchema().entities(entityTypes);
    const schemaDict = schema.build();

    // Preprocess to get token structure
    const { tokens: combinedTokens } = preprocessForInference(text, schemaDict);

    // Build the full input string with schema tokens
    const fullInput = combinedTokens.join(' ');
    const encoded = this.modelRunner.encode(fullInput, { addSpecialTokens: true });

    // Run the model
    const result = await this.modelRunner.runEncoder(encoded.inputIds, encoded.attentionMask);
    const embeddings = result.lastHiddenState;
    const seqLen = result.shape[1];

    const tokenStrings = encoded.tokens;
    const inputIds = encoded.inputIds;

    // Special token IDs (from debug output)
    const E_TOKEN_ID = 128005n;  // [E] token
    const SEP_TEXT_TOKEN_ID = 128002n;  // [SEP_TEXT] token

    // Find [E] token positions and map to entity types
    // Entity type embedding is at position right after [E]
    const entityTypePositions: Map<string, number> = new Map();
    let entityTypeIndex = 0;

    for (let i = 0; i < inputIds.length - 1; i++) {
      if (inputIds[i] === E_TOKEN_ID) {
        // The entity type is at position i+1
        if (entityTypeIndex < entityTypesList.length) {
          entityTypePositions.set(entityTypesList[entityTypeIndex], i + 1);
          entityTypeIndex++;
        }
      }
    }

    // Find [SEP_TEXT] position - text starts after this
    let textStartIdx = -1;
    for (let i = 0; i < inputIds.length; i++) {
      if (inputIds[i] === SEP_TEXT_TOKEN_ID) {
        textStartIdx = i + 1;
        break;
      }
    }

    if (textStartIdx === -1) {
      // Fallback: estimate based on token content
      for (let i = 0; i < tokenStrings.length; i++) {
        if (tokenStrings[i] === '[SEP_TEXT]') {
          textStartIdx = i + 1;
          break;
        }
      }
    }

    if (textStartIdx === -1) {
      console.warn('Could not find [SEP_TEXT] token, using fallback');
      textStartIdx = Math.floor(seqLen * 0.4);
    }

    // Find text end (before [SEP])
    let textEndIdx = seqLen - 1;
    for (let i = textStartIdx; i < inputIds.length; i++) {
      if (inputIds[i] === 2n) {  // [SEP] token
        textEndIdx = i;
        break;
      }
    }

    // Get entity type embeddings
    const entityTypeEmbeddings: Map<string, Float32Array> = new Map();
    for (const [entityType, pos] of entityTypePositions) {
      const emb = getEmbedding(embeddings, pos, this.hiddenSize);
      entityTypeEmbeddings.set(entityType, emb);
    }

    // Build word boundaries from subword tokens
    // Tokens starting with ▁ indicate word start in SentencePiece
    interface WordBoundary {
      startTokenIdx: number;
      endTokenIdx: number;  // inclusive
      text: string;
    }

    const wordBoundaries: WordBoundary[] = [];
    let currentWordStart = textStartIdx;
    let currentWordText = '';

    for (let i = textStartIdx; i < textEndIdx; i++) {
      const token = tokenStrings[i];
      const isWordStart = token.startsWith('▁') || i === textStartIdx;

      if (isWordStart && i > textStartIdx) {
        // Save previous word
        if (currentWordText) {
          wordBoundaries.push({
            startTokenIdx: currentWordStart,
            endTokenIdx: i - 1,
            text: currentWordText.replace(/^▁/, ''),
          });
        }
        currentWordStart = i;
        currentWordText = token;
      } else {
        currentWordText += token;
      }
    }

    // Don't forget the last word
    if (currentWordText) {
      wordBoundaries.push({
        startTokenIdx: currentWordStart,
        endTokenIdx: textEndIdx - 1,
        text: currentWordText.replace(/^▁/, ''),
      });
    }

    // Tokenize the original text to get character offsets
    const originalTextTokens = tokenize(text, true);

    // Extract spans at word boundaries and score against entity types
    const resultEntities: Record<string, EntityResult[]> = {};
    for (const entityType of entityTypesList) {
      resultEntities[entityType] = [];
    }

    const numWords = Math.min(wordBoundaries.length, originalTextTokens.length);

    // For each possible span (in terms of words)
    for (let startWord = 0; startWord < numWords; startWord++) {
      for (let spanWidth = 0; spanWidth < this.maxWidth && startWord + spanWidth < numWords; spanWidth++) {
        const endWord = startWord + spanWidth;

        // Get token indices for this span
        const startTokenIdx = wordBoundaries[startWord].startTokenIdx;
        const endTokenIdx = wordBoundaries[endWord].endTokenIdx;

        if (endTokenIdx >= seqLen) continue;

        // Compute span embedding using start and end token embeddings
        // GLiNER uses: span_repr = FFN(concat(start_emb, end_emb))
        // We approximate with: span_repr = (start_emb + end_emb) / 2
        const startEmb = getEmbedding(embeddings, startTokenIdx, this.hiddenSize);
        const endEmb = getEmbedding(embeddings, endTokenIdx, this.hiddenSize);

        const spanEmb = new Float32Array(this.hiddenSize);
        let spanNorm = 0;
        for (let i = 0; i < this.hiddenSize; i++) {
          spanEmb[i] = (startEmb[i] + endEmb[i]) / 2;
          spanNorm += spanEmb[i] * spanEmb[i];
        }
        spanNorm = Math.sqrt(spanNorm);

        // Compute cosine similarity with each entity type
        // and find the best match using winner-takes-all
        let bestType = '';
        let bestScore = -Infinity;
        let secondBestScore = -Infinity;

        for (const [entityType, typeEmb] of entityTypeEmbeddings) {
          // Cosine similarity
          let dotProduct = 0;
          let typeNorm = 0;
          for (let i = 0; i < this.hiddenSize; i++) {
            dotProduct += spanEmb[i] * typeEmb[i];
            typeNorm += typeEmb[i] * typeEmb[i];
          }
          typeNorm = Math.sqrt(typeNorm);

          const cosSim = dotProduct / (spanNorm * typeNorm);

          if (cosSim > bestScore) {
            secondBestScore = bestScore;
            bestScore = cosSim;
            bestType = entityType;
          } else if (cosSim > secondBestScore) {
            secondBestScore = cosSim;
          }
        }

        // Apply span length penalty (prefer shorter spans)
        const spanLength = endWord - startWord + 1;
        const lengthPenalty = 0.015 * (spanLength - 1);
        const adjustedScore = bestScore - lengthPenalty;

        // Require a minimum margin over the second best type
        const margin = bestScore - secondBestScore;
        const marginThreshold = 0.003; // Small margin required

        // Only add if:
        // 1. Adjusted score exceeds threshold
        // 2. There's some margin over the second best type
        const adjustedThreshold = 0.92 + threshold * 0.03; // threshold=0.3 -> 0.929, threshold=0.5 -> 0.935

        if (adjustedScore >= adjustedThreshold && margin >= marginThreshold && bestType) {
          // Map back to original text positions
          if (startWord < originalTextTokens.length && endWord < originalTextTokens.length) {
            const startChar = originalTextTokens[startWord].start;
            const endChar = originalTextTokens[endWord].end;
            const entityText = text.slice(startChar, endChar);

            resultEntities[bestType].push({
              text: entityText,
              start: startChar,
              end: endChar,
              score: adjustedScore,
            });
          }
        }
      }
    }

    // Remove overlapping entities (keep highest score) and sort
    const finalEntities: Record<string, string[]> = {};

    for (const [entityType, entities] of Object.entries(resultEntities)) {
      // Sort by score descending
      entities.sort((a, b) => b.score - a.score);

      // Remove overlapping spans
      const filtered: EntityResult[] = [];
      for (const entity of entities) {
        const overlaps = filtered.some(
          (existing) =>
            (entity.start >= existing.start && entity.start < existing.end) ||
            (entity.end > existing.start && entity.end <= existing.end) ||
            (entity.start <= existing.start && entity.end >= existing.end)
        );

        if (!overlaps) {
          filtered.push(entity);
        }
      }

      // Extract just the text
      finalEntities[entityType] = filtered.map((e) => e.text);
    }

    return { entities: finalEntities };
  }

  /**
   * Classify text into categories.
   *
   * @param text - Input text to classify
   * @param schema - Classification schema
   * @param options - Classification options
   */
  async classifyText(
    text: string,
    schema: Record<string, string[] | { labels: string[]; multi_label?: boolean }>,
    options: GLiNER2Options = {}
  ): Promise<ClassifyTextResult> {
    const { threshold = 0.5 } = options;

    // Build schema
    const schemaBuilder = this.createSchema();
    for (const [task, config] of Object.entries(schema)) {
      if (Array.isArray(config)) {
        schemaBuilder.classification(task, config);
      } else {
        schemaBuilder.classification(task, config.labels, {
          multi_label: config.multi_label,
        });
      }
    }
    const schemaDict = schemaBuilder.build();

    // Preprocess
    const { tokens: combinedTokens } = preprocessForInference(text, schemaDict);

    // Encode and run model
    const fullInput = combinedTokens.join(' ');
    const encoded = this.modelRunner.encode(fullInput, { addSpecialTokens: true });
    const modelResult = await this.modelRunner.runEncoder(encoded.inputIds, encoded.attentionMask);

    // For classification, we use [CLS] token embedding
    const clsEmbedding = getEmbedding(modelResult.lastHiddenState, 0, this.hiddenSize);

    const result: ClassifyTextResult = {};

    for (const [task, config] of Object.entries(schema)) {
      const labels = Array.isArray(config) ? config : config.labels;
      const multiLabel = !Array.isArray(config) && config.multi_label;

      // Find label embeddings in the encoded sequence
      const labelScores: number[] = [];

      for (const label of labels) {
        // Search for label in tokens
        let labelPos = -1;
        for (let i = 0; i < encoded.tokens.length; i++) {
          const token = encoded.tokens[i].replace(/^▁/, '').toLowerCase();
          if (label.toLowerCase().includes(token) || token.includes(label.toLowerCase())) {
            labelPos = i;
            break;
          }
        }

        if (labelPos !== -1) {
          const labelEmb = getEmbedding(modelResult.lastHiddenState, labelPos, this.hiddenSize);
          const similarity = cosineSimilarity(clsEmbedding, labelEmb, 0, 0, this.hiddenSize);
          labelScores.push(similarity);
        } else {
          labelScores.push(0);
        }
      }

      // Apply classification logic
      const classificationResults = extractClassification(labelScores, labels, {
        multiLabel,
        threshold,
      });

      if (multiLabel) {
        result[task] = classificationResults.map((r) => r.label);
      } else {
        result[task] = classificationResults.length > 0 ? classificationResults[0].label : '';
      }
    }

    return result;
  }

  /**
   * Extract structured JSON data from text.
   *
   * @param text - Input text to process
   * @param schema - Structure definition
   * @param options - Extraction options
   */
  async extractJson(
    text: string,
    schema: Record<string, string[]>,
    options: GLiNER2Options = {}
  ): Promise<ExtractJsonResult> {
    const { threshold = 0.5 } = options;

    // Build schema from shorthand notation
    const schemaBuilder = this.createSchema();
    for (const [structName, fields] of Object.entries(schema)) {
      const builder = schemaBuilder.structure(structName);
      for (const field of fields) {
        // Parse field notation: "name::type::description"
        const parts = field.split('::');
        const name = parts[0];
        const dtype = (parts[1] as FieldDType) || 'list';
        const description = parts[2];
        builder.field(name, { dtype, description });
      }
    }
    const schemaDict = schemaBuilder.build();

    // Preprocess
    const { tokens: combinedTokens } = preprocessForInference(text, schemaDict);

    // Encode and run model
    const fullInput = combinedTokens.join(' ');
    const encoded = this.modelRunner.encode(fullInput, { addSpecialTokens: true });
    void this.modelRunner.runEncoder(encoded.inputIds, encoded.attentionMask);

    const result: ExtractJsonResult = {};

    // For each structure, extract field values
    for (const [structName, fieldSpecs] of Object.entries(schema)) {
      const structEntries: Array<Record<string, string | string[]>> = [];
      const entry: Record<string, string | string[]> = {};

      for (const fieldSpec of fieldSpecs) {
        const parts = fieldSpec.split('::');
        const fieldName = parts[0];
        const dtype = (parts[1] as FieldDType) || 'list';

        // Extract entities for this field
        const fieldResult = await this.extractEntities(text, [fieldName], { threshold });
        const values = fieldResult.entities[fieldName] || [];

        if (dtype === 'str') {
          entry[fieldName] = values.length > 0 ? values[0] : '';
        } else {
          entry[fieldName] = values;
        }
      }

      if (Object.keys(entry).length > 0) {
        structEntries.push(entry);
      }

      result[structName] = structEntries;
    }

    return result;
  }

  /**
   * Extract relations between entities.
   *
   * @param text - Input text to process
   * @param relationTypes - Relation types to extract
   * @param options - Extraction options
   */
  async extractRelations(
    text: string,
    relationTypes: string[] | Record<string, string>,
    options: GLiNER2Options = {}
  ): Promise<ExtractRelationsResult> {
    void options.threshold; // Threshold will be used in full implementation

    // Build schema
    const schema = this.createSchema().relations(relationTypes);
    const schemaDict = schema.build();

    // Preprocess
    const { tokens: combinedTokens } = preprocessForInference(text, schemaDict);

    // Encode and run model
    const fullInput = combinedTokens.join(' ');
    const encoded = this.modelRunner.encode(fullInput, { addSpecialTokens: true });
    void this.modelRunner.runEncoder(encoded.inputIds, encoded.attentionMask);

    const relationTypesList = Array.isArray(relationTypes)
      ? relationTypes
      : Object.keys(relationTypes);

    // Relation extraction requires finding entity pairs and their relationships
    // This is a simplified implementation
    const result: Record<string, Array<[string, string]>> = {};
    for (const type of relationTypesList) {
      result[type] = [];
    }

    return { relation_extraction: result };
  }

  /**
   * Unified extraction using a schema.
   *
   * @param text - Input text to process
   * @param schema - Schema defining what to extract
   * @param options - Extraction options
   */
  async extract(
    text: string,
    schema: Schema,
    options: GLiNER2Options = {}
  ): Promise<ExtractResult> {
    const { threshold = 0.5 } = options;

    const schemaDict = schema.build();
    const result: ExtractResult = {};

    // Extract entities if defined
    if (Object.keys(schemaDict.entities).length > 0) {
      const entityResult = await this.extractEntities(text, schemaDict.entities, { threshold });
      result.entities = entityResult.entities;
    }

    // Extract relations if defined
    if (schemaDict.relations.length > 0) {
      const relationTypes: Record<string, string> = {};
      for (const rel of schemaDict.relations) {
        for (const relName of Object.keys(rel)) {
          relationTypes[relName] = '';
        }
      }
      const relResult = await this.extractRelations(text, relationTypes, { threshold });
      result.relation_extraction = relResult.relation_extraction;
    }

    return result;
  }

  /**
   * Check if the model is loaded and ready.
   */
  isReady(): boolean {
    return this.modelRunner.isLoaded() && this.modelRunner.isTokenizerLoaded();
  }

  /**
   * Close the model and release resources.
   */
  async close(): Promise<void> {
    await this.modelRunner.close();
  }
}
