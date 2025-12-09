/**
 * Debug script for tokenizer.
 */

import { AutoTokenizer } from '@huggingface/transformers';
import * as path from 'node:path';

const MODELS_DIR = path.join(import.meta.dirname, '..', 'models');

async function main() {
  console.log('Loading tokenizer from:', MODELS_DIR);

  const tokenizer = await AutoTokenizer.from_pretrained(MODELS_DIR, {
    local_files_only: true,
  });

  console.log('Tokenizer loaded!');
  console.log('Tokenizer type:', tokenizer.constructor.name);

  const text = 'Hello world!';
  console.log('\nTest text:', text);

  // Try tokenize method
  console.log('\n--- tokenize() ---');
  const tokens = tokenizer.tokenize(text);
  console.log('Tokens:', tokens);
  console.log('Token types:', tokens.map(t => typeof t));

  // Try encode method
  console.log('\n--- encode() ---');
  const ids = tokenizer.encode(text);
  console.log('IDs:', ids);
  console.log('ID types:', ids.map((id: unknown) => typeof id));

  // Try calling tokenizer directly
  console.log('\n--- tokenizer() ---');
  const result = tokenizer(text, { add_special_tokens: true, return_tensors: false });
  console.log('Result keys:', Object.keys(result));
  console.log('input_ids:', result.input_ids);
  console.log('input_ids type:', typeof result.input_ids);
  if (Array.isArray(result.input_ids)) {
    console.log('First id type:', typeof result.input_ids[0]);
  }

  console.log('\n✅ Debug complete!');
}

main().catch(console.error);
