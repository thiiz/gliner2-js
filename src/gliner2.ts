/**
 * GLiNER2 - Main API class for information extraction.
 *
 * Provides the same interface as the Python GLiNER2 library.
 */

import * as path from 'node:path';
import { ModelRunner, type Tokenizer } from './inference.js';
import { Schema, createSchema, type FieldDType } from './schema.js';
import { preprocessForInference } from './schema-transformer.js';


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
 * const result = extractor.extractEntities(
 *   'Apple CEO Tim Cook announced iPhone 15 in Cupertino.',
 *   ['company', 'person', 'product', 'location']
 * );
 * // { entities: { company: ['Apple'], person: ['Tim Cook'], ... } }
 * ```
 */
export class GLiNER2 {
  private modelRunner: ModelRunner;
  private tokenizer: Tokenizer | null = null;
  private maxWidth = 8;

  private constructor() {
    this.modelRunner = new ModelRunner({ maxWidth: this.maxWidth });
  }

  /**
   * Load a pre-trained GLiNER2 model from a directory.
   *
   * The directory should contain:
   * - model.onnx: The ONNX model file
   * - tokenizer.json: The tokenizer configuration
   */
  static async fromPretrained(modelPath: string): Promise<GLiNER2> {
    const instance = new GLiNER2();

    const modelFile = path.join(modelPath, 'model.onnx');
    const tokenizerFile = path.join(modelPath, 'tokenizer.json');

    await instance.modelRunner.load(modelFile);
    await instance.modelRunner.loadTokenizer(tokenizerFile);
    instance.tokenizer = instance.modelRunner.getTokenizer();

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
    const { threshold: _threshold = 0.5 } = options;

    // Build schema
    const schema = this.createSchema().entities(entityTypes);
    const schemaDict = schema.build();

    // Preprocess (result will be used when ONNX integration is complete)
    void preprocessForInference(text, schemaDict);

    // TODO: Full implementation requires proper ONNX model integration
    // For now, return placeholder structure

    const entityTypesList = Array.isArray(entityTypes)
      ? entityTypes
      : Object.keys(entityTypes);

    const result: Record<string, string[]> = {};
    for (const type of entityTypesList) {
      result[type] = [];
    }

    return { entities: result };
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
    const { threshold: _threshold = 0.5 } = options;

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
    const { tokens: _tokens, taskTypes: _taskTypes } = preprocessForInference(text, schemaDict);

    // TODO: Full implementation requires proper ONNX model integration
    // For now, return placeholder structure

    const result: ClassifyTextResult = {};
    for (const task of Object.keys(schema)) {
      result[task] = '';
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
    const { threshold: _threshold = 0.5 } = options;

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
    const { tokens: _tokens, taskTypes: _taskTypes } = preprocessForInference(text, schemaDict);

    // TODO: Full implementation requires proper ONNX model integration
    // For now, return placeholder structure

    const result: ExtractJsonResult = {};
    for (const structName of Object.keys(schema)) {
      result[structName] = [];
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
    const { threshold: _threshold = 0.5 } = options;

    // Build schema
    const schema = this.createSchema().relations(relationTypes);
    const schemaDict = schema.build();

    // Preprocess
    const { tokens: _tokens, taskTypes: _taskTypes } = preprocessForInference(text, schemaDict);

    // TODO: Full implementation requires proper ONNX model integration
    // For now, return placeholder structure

    const relationTypesList = Array.isArray(relationTypes)
      ? relationTypes
      : Object.keys(relationTypes);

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
    const { threshold: _threshold = 0.5 } = options;

    const schemaDict = schema.build();

    // Preprocess
    const { tokens: _tokens, taskTypes: _taskTypes } = preprocessForInference(text, schemaDict);

    // TODO: Full implementation requires proper ONNX model integration
    // For now, return placeholder structure

    const result: ExtractResult = {};

    if (Object.keys(schemaDict.entities).length > 0) {
      result.entities = {};
      for (const type of Object.keys(schemaDict.entities)) {
        result.entities[type] = [];
      }
    }

    if (schemaDict.relations.length > 0) {
      result.relation_extraction = {};
      for (const rel of schemaDict.relations) {
        for (const relName of Object.keys(rel)) {
          result.relation_extraction[relName] = [];
        }
      }
    }

    return result;
  }

  /**
   * Check if the model is loaded and ready.
   */
  isReady(): boolean {
    return this.modelRunner.isLoaded() && this.tokenizer !== null;
  }

  /**
   * Close the model and release resources.
   */
  async close(): Promise<void> {
    await this.modelRunner.close();
  }
}
