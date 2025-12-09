/**
 * Debug script to understand token structure in the model input.
 */

import { GLiNER2 } from './index.js';
import { preprocessForInference } from './schema-transformer.js';
import { createSchema } from './schema.js';
import * as path from 'node:path';

const MODELS_DIR = path.join(import.meta.dirname, '..', 'models');

async function main() {
  console.log('🔍 Token Structure Debug\n');

  // Load model
  const extractor = await GLiNER2.fromPretrained(MODELS_DIR);
  console.log('Model loaded!\n');

  const text = 'Apple CEO Tim Cook announced iPhone 15 in Cupertino.';
  const entityTypes = ['company', 'person', 'product', 'location'];

  // Build schema and preprocess
  const schema = createSchema().entities(entityTypes);
  const schemaDict = schema.build();

  console.log('=== Schema Dict ===');
  console.log(JSON.stringify(schemaDict, null, 2));

  const { tokens: combinedTokens, schemaTokens, textTokens, taskTypes } = preprocessForInference(text, schemaDict);

  console.log('\n=== Schema Tokens ===');
  console.log(schemaTokens);

  console.log('\n=== Text Tokens ===');
  console.log(textTokens);

  console.log('\n=== Combined Tokens (before HF tokenization) ===');
  console.log(combinedTokens);
  console.log('Total combined tokens:', combinedTokens.length);

  // Now let's see what the HF tokenizer produces
  const modelRunner = (extractor as any).modelRunner;
  const fullInput = combinedTokens.join(' ');

  console.log('\n=== Full Input String ===');
  console.log(fullInput);

  const encoded = modelRunner.encode(fullInput, { addSpecialTokens: true });

  console.log('\n=== HF Tokenizer Output ===');
  console.log('Number of tokens:', encoded.tokens.length);
  console.log('Tokens:');
  encoded.tokens.forEach((token: string, idx: number) => {
    console.log(`  ${idx.toString().padStart(3)}: "${token}" -> ${encoded.inputIds[idx]}`);
  });

  // Find special tokens
  console.log('\n=== Special Token Positions ===');
  const specialTokens = ['[E]', '[P]', '[SEP_TEXT]', '[SEP_STRUCT]', '(', ')'];
  for (const special of specialTokens) {
    const positions: number[] = [];
    encoded.tokens.forEach((token: string, idx: number) => {
      const cleanToken = token.replace(/^▁/, '').toLowerCase();
      if (cleanToken === special.toLowerCase() ||
        token.toLowerCase() === special.toLowerCase() ||
        cleanToken.includes(special.toLowerCase().replace(/[\[\]]/g, ''))) {
        positions.push(idx);
      }
    });
    if (positions.length > 0) {
      console.log(`  ${special}: positions ${positions.join(', ')}`);
    }
  }

  // Find entity type positions
  console.log('\n=== Entity Type Token Positions ===');
  for (const entityType of entityTypes) {
    const positions: number[] = [];
    encoded.tokens.forEach((token: string, idx: number) => {
      const cleanToken = token.replace(/^▁/, '').toLowerCase();
      if (cleanToken === entityType.toLowerCase()) {
        positions.push(idx);
      }
    });
    console.log(`  ${entityType}: positions ${positions.join(', ') || 'not found as exact match'}`);
  }

  // Look for where text content starts
  console.log('\n=== Looking for text content ===');
  const textWords = text.toLowerCase().split(' ');
  console.log('Text words:', textWords);

  for (const word of textWords.slice(0, 5)) {
    const positions: number[] = [];
    encoded.tokens.forEach((token: string, idx: number) => {
      const cleanToken = token.replace(/^▁/, '').toLowerCase();
      if (cleanToken === word.toLowerCase().replace(/[.,!?]/g, '')) {
        positions.push(idx);
      }
    });
    if (positions.length > 0) {
      console.log(`  "${word}": positions ${positions.join(', ')}`);
    }
  }

  await extractor.close();
  console.log('\n✅ Debug complete!');
}

main().catch(console.error);
