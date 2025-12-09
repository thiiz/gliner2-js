/**
 * Schema Transformer - converts Schema objects to token sequences for the model.
 *
 * Ported from processor.py SchemaTransformer class (inference-only).
 */

import type { SchemaDict } from './schema.js';
import { tokenizeText } from './tokenizer.js';

// Special tokens used for schema processing
export const SPECIAL_TOKENS = {
  SEP_STRUCT: '[SEP_STRUCT]',
  SEP_TEXT: '[SEP_TEXT]',
  P_TOKEN: '[P]',
  C_TOKEN: '[C]',
  E_TOKEN: '[E]',
  R_TOKEN: '[R]',
  L_TOKEN: '[L]',
  EXAMPLE_TOKEN: '[EXAMPLE]',
  OUTPUT_EXAMPLE_TOKEN: '[OUTPUT]',
  DESCRIPTION_TOKEN: '[DESCRIPTION]',
} as const;

export interface TransformedSchema {
  schemas: string[][];
  taskTypes: string[];
}

/**
 * Transform schema into a linear token structure.
 */
export function transformSchema(
  parent: string,
  fields: string[],
  options: {
    childPrefix?: string;
    prompt?: string;
    labelDescriptions?: Record<string, string>;
    exampleMode?: 'descriptions' | 'none';
  } = {}
): string[] {
  const {
    childPrefix = SPECIAL_TOKENS.C_TOKEN,
    prompt,
    labelDescriptions,
    exampleMode = 'descriptions',
  } = options;

  // Build the main prompt string
  let promptStr = parent;
  if (prompt) {
    promptStr = `${parent}: ${prompt}`;
  }

  // Append label descriptions if applicable
  if (exampleMode === 'descriptions' && labelDescriptions) {
    const descriptions = Object.entries(labelDescriptions).filter(([label]) =>
      fields.includes(label)
    );
    for (const [label, desc] of descriptions) {
      promptStr += ` ${SPECIAL_TOKENS.DESCRIPTION_TOKEN} ${label}: ${desc}`;
    }
  }

  // Construct the schema tokens
  const schemaTokens = ['(', SPECIAL_TOKENS.P_TOKEN, promptStr, '('];
  for (const field of fields) {
    schemaTokens.push(childPrefix, field);
  }
  schemaTokens.push(')', ')');

  return schemaTokens;
}

/**
 * Infer schema tokens from a SchemaDict for inference.
 * This is a simplified version without training-time sampling.
 */
export function inferFromSchema(schema: SchemaDict): TransformedSchema {
  const inferredSchemas: string[][] = [];
  const taskTypes: string[] = [];

  // --- Process JSON Structures ---
  if (schema.json_structures && schema.json_structures.length > 0) {
    const jsonDescriptions = schema.json_descriptions || {};

    // Group by parent
    const groups: Record<string, Record<string, string>[]> = {};
    for (const item of schema.json_structures) {
      for (const [parent, fields] of Object.entries(item)) {
        if (!groups[parent]) {
          groups[parent] = [];
        }
        groups[parent].push(fields);
      }
    }

    for (const [parent, occurrences] of Object.entries(groups)) {
      // Get all fields
      const allFields = new Set<string>();
      for (const occ of occurrences) {
        for (const key of Object.keys(occ)) {
          allFields.add(key);
        }
      }
      const chosenFields = Array.from(allFields);

      if (chosenFields.length === 0) continue;

      // Get descriptions for this parent
      const labelDescs = jsonDescriptions[parent] || {};
      const exampleMode = Object.keys(labelDescs).length > 0 ? 'descriptions' : 'none';

      inferredSchemas.push(
        transformSchema(parent, chosenFields, {
          childPrefix: SPECIAL_TOKENS.C_TOKEN,
          labelDescriptions: labelDescs,
          exampleMode: exampleMode as 'descriptions' | 'none',
        })
      );
      taskTypes.push('json_structures');
    }
  }

  // --- Process Entities ---
  if (schema.entities && Object.keys(schema.entities).length > 0) {
    const entityFields = Object.keys(schema.entities);
    const entityDescs = schema.entity_descriptions || {};
    const exampleMode = Object.keys(entityDescs).length > 0 ? 'descriptions' : 'none';

    inferredSchemas.push(
      transformSchema('entities', entityFields, {
        childPrefix: SPECIAL_TOKENS.E_TOKEN,
        labelDescriptions: entityDescs,
        exampleMode: exampleMode as 'descriptions' | 'none',
      })
    );
    taskTypes.push('entities');
  }

  // --- Process Relations ---
  if (schema.relations && schema.relations.length > 0) {
    for (const item of schema.relations) {
      for (const [parent, _fields] of Object.entries(item)) {
        const fieldNames = ['head', 'tail'];
        inferredSchemas.push(
          transformSchema(parent, fieldNames, {
            childPrefix: SPECIAL_TOKENS.R_TOKEN,
          })
        );
        taskTypes.push('relations');
      }
    }
  }

  // --- Process Classifications ---
  if (schema.classifications && schema.classifications.length > 0) {
    for (const item of schema.classifications) {
      const labels = item.labels;
      const labelDescs = item.label_descriptions || {};
      const exampleMode = Object.keys(labelDescs).length > 0 ? 'descriptions' : 'none';

      inferredSchemas.push(
        transformSchema(item.task, labels, {
          childPrefix: SPECIAL_TOKENS.L_TOKEN,
          prompt: undefined,
          labelDescriptions: labelDescs,
          exampleMode: exampleMode as 'descriptions' | 'none',
        })
      );
      taskTypes.push('classifications');
    }
  }

  return {
    schemas: inferredSchemas,
    taskTypes,
  };
}

/**
 * Build the full input tokens combining schema and text.
 */
export function buildInputTokens(
  schemaTokens: string[][],
  textTokens: string[]
): string[] {
  // Flatten all schema tokens with separator
  const allTokens: string[] = [];

  for (let i = 0; i < schemaTokens.length; i++) {
    allTokens.push(...schemaTokens[i]);
    if (i < schemaTokens.length - 1) {
      allTokens.push(SPECIAL_TOKENS.SEP_STRUCT);
    }
  }

  // Add text separator and text tokens
  allTokens.push(SPECIAL_TOKENS.SEP_TEXT);
  allTokens.push(...textTokens);

  return allTokens;
}

/**
 * Full preprocessing: schema + text → token sequence.
 */
export function preprocessForInference(
  text: string,
  schema: SchemaDict
): {
  tokens: string[];
  schemaTokens: string[][];
  textTokens: string[];
  taskTypes: string[];
} {
  // Add period if missing
  let processedText = text;
  if (!processedText.endsWith('.') && !processedText.endsWith('!') && !processedText.endsWith('?')) {
    processedText += '.';
  }

  // Tokenize text
  const textTokens = tokenizeText(processedText, true);

  // Transform schema
  const { schemas: schemaTokens, taskTypes } = inferFromSchema(schema);

  // Build full input
  const tokens = buildInputTokens(schemaTokens, textTokens);

  return {
    tokens,
    schemaTokens,
    textTokens,
    taskTypes,
  };
}
