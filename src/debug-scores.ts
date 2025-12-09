/**
 * Debug script to analyze embedding scores.
 */

import { GLiNER2 } from './index.js';
import { preprocessForInference } from './schema-transformer.js';
import { createSchema } from './schema.js';
import * as path from 'node:path';

const MODELS_DIR = path.join(import.meta.dirname, '..', 'models');

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

async function main() {
  console.log('🔍 Embedding Score Debug\n');

  // Load model
  const extractor = await GLiNER2.fromPretrained(MODELS_DIR);
  const modelRunner = (extractor as any).modelRunner;
  const hiddenSize = (extractor as any).hiddenSize;
  console.log('Model loaded! Hidden size:', hiddenSize);

  const text = 'Apple CEO Tim Cook announced iPhone 15 in Cupertino.';
  const entityTypes = ['company', 'person', 'product', 'location'];

  // Build schema and preprocess
  const schema = createSchema().entities(entityTypes);
  const schemaDict = schema.build();

  const { tokens: combinedTokens } = preprocessForInference(text, schemaDict);
  const fullInput = combinedTokens.join(' ');
  const encoded = modelRunner.encode(fullInput, { addSpecialTokens: true });

  // Run model
  const result = await modelRunner.runEncoder(encoded.inputIds, encoded.attentionMask);
  const embeddings = result.lastHiddenState;

  const inputIds = encoded.inputIds;
  const tokenStrings = encoded.tokens;

  // Special token IDs
  const E_TOKEN_ID = 128005n;
  const SEP_TEXT_TOKEN_ID = 128002n;

  // Find entity type positions
  const entityTypePositions: Map<string, number> = new Map();
  let entityTypeIndex = 0;

  for (let i = 0; i < inputIds.length - 1; i++) {
    if (inputIds[i] === E_TOKEN_ID) {
      if (entityTypeIndex < entityTypes.length) {
        entityTypePositions.set(entityTypes[entityTypeIndex], i + 1);
        console.log(`Entity type "${entityTypes[entityTypeIndex]}" at position ${i + 1} (token: "${tokenStrings[i + 1]}")`);
        entityTypeIndex++;
      }
    }
  }

  // Find text start
  let textStartIdx = -1;
  for (let i = 0; i < inputIds.length; i++) {
    if (inputIds[i] === SEP_TEXT_TOKEN_ID) {
      textStartIdx = i + 1;
      break;
    }
  }
  console.log(`\nText starts at position ${textStartIdx}`);

  // Get embeddings
  function getEmbedding(embeddings: Float32Array, tokenIdx: number, hiddenSize: number): Float32Array {
    const start = tokenIdx * hiddenSize;
    return embeddings.slice(start, start + hiddenSize);
  }

  // Get entity type embeddings
  console.log('\n=== Entity Type Embeddings (first 5 values) ===');
  for (const [entityType, pos] of entityTypePositions) {
    const emb = getEmbedding(embeddings, pos, hiddenSize);
    console.log(`${entityType}: [${emb.slice(0, 5).join(', ')}]`);

    // Check embedding magnitude
    let magnitude = 0;
    for (let i = 0; i < hiddenSize; i++) {
      magnitude += emb[i] * emb[i];
    }
    console.log(`  Magnitude: ${Math.sqrt(magnitude).toFixed(4)}`);
  }

  // Get text token embeddings and compute scores
  console.log('\n=== Text Token Scores ===');
  const textTokens = ['apple', 'ceo', 'tim', 'cook', 'announced', 'iphone', '15', 'in', 'cupertino', '.'];

  for (let i = 0; i < Math.min(10, tokenStrings.length - textStartIdx); i++) {
    const tokenIdx = textStartIdx + i;
    const tokenEmb = getEmbedding(embeddings, tokenIdx, hiddenSize);

    console.log(`\nToken ${i}: "${tokenStrings[tokenIdx]}"`);

    for (const [entityType, typePos] of entityTypePositions) {
      const typeEmb = getEmbedding(embeddings, typePos, hiddenSize);

      // Dot product
      let dotProduct = 0;
      for (let j = 0; j < hiddenSize; j++) {
        dotProduct += tokenEmb[j] * typeEmb[j];
      }

      // Also compute cosine similarity for comparison
      let normToken = 0, normType = 0;
      for (let j = 0; j < hiddenSize; j++) {
        normToken += tokenEmb[j] * tokenEmb[j];
        normType += typeEmb[j] * typeEmb[j];
      }
      const cosineSim = dotProduct / (Math.sqrt(normToken) * Math.sqrt(normType));

      const sigmoidScore = sigmoid(dotProduct);

      console.log(`  ${entityType}: dot=${dotProduct.toFixed(2)}, cosine=${cosineSim.toFixed(4)}, sigmoid=${sigmoidScore.toFixed(4)}`);
    }
  }

  await extractor.close();
  console.log('\n✅ Debug complete!');
}

main().catch(console.error);
