/**
 * GLiNER2 - Schema-based information extraction for Node.js
 *
 * @packageDocumentation
 */

// Main API
export { GLiNER2 } from './gliner2.js';
export type {
  ExtractEntitiesResult,
  ClassifyTextResult,
  ExtractJsonResult,
  ExtractRelationsResult,
  ExtractResult,
  GLiNER2Options,
} from './gliner2.js';

// Schema building
export { Schema, StructureBuilder, createSchema } from './schema.js';
export type { SchemaDict, FieldConfig, ClassificationConfig, FieldDType } from './schema.js';

// Tokenization
export { tokenize, tokenizeText } from './tokenizer.js';
export type { Token } from './tokenizer.js';

// Schema transformation
export { SPECIAL_TOKENS, inferFromSchema, preprocessForInference } from './schema-transformer.js';

// Low-level inference (for advanced usage)
export { ModelRunner, Tokenizer } from './inference.js';

// Post-processing utilities
export { sigmoid, softmax, extractEntitySpans, extractClassification } from './post-process.js';
export type { EntityResult, ClassificationResult, RelationResult, SpanScore } from './post-process.js';
